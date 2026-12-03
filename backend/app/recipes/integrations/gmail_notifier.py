import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import io
import pandas as pd
from typing import Dict, Any, List, Optional
from backend.app.recipes.base.recipe import BaseRecipe, RecipePort
from backend.app.core.logging import logger

# Bookkeeping columns written by agents and the engine. They mean nothing to an email reader,
# so they are left out of the CSV attachment unless "Attach Columns" names them.
INTERNAL_COLUMNS = {
    "next_node_id", "route_source", "hub_instruction", "plan_source", "execution_mode",
    "provider_used", "model_used", "fallback_reason", "fetch_status", "fetch_error",
    "content_source", "is_valid_json", "schema_valid", "parsing_error", "clean_json",
    "worker_contributions", "agent_trajectory",
}


def attachment_frame(df: pd.DataFrame, attach_columns: Any = None) -> pd.DataFrame:
    """The rows to attach: the named columns (in that order) if given, else everything except
    internal bookkeeping columns."""
    if attach_columns:
        cols = attach_columns if isinstance(attach_columns, list) else str(attach_columns).split(",")
        wanted = [str(c).strip() for c in cols if str(c).strip()]
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            raise ValueError(f"Gmail: attach column(s) {missing} not in the incoming data (columns: {list(df.columns)}).")
        return df[wanted]
    keep = [c for c in df.columns if str(c) not in INTERNAL_COLUMNS]
    return df[keep] if keep else df


class GmailRecipe(BaseRecipe):
    recipe_id = "gmail"
    name = "Gmail"
    version = "1.0.0"
    category = "integrations"
    description = "Sends automated email notifications, HTML performance reports, or exported CSV attachments via Gmail / SMTP."
    input_types = ["dataframe"]
    output_types = ["dataframe"]

    inputs = [
        RecipePort(
            id="input",
            label="Input Data / Metrics",
            type="dataframe",
            required=False,
            max_connections=1,
            description="Upstream dataset or metrics to email"
        )
    ]

    outputs = [
        RecipePort(
            id="output",
            label="Passthrough Output",
            type="dataframe",
            description="Passthrough dataset for downstream nodes"
        )
    ]

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "to_email": {
                    "type": "string",
                    "title": "Recipient Email Address(es)",
                    "description": "Recipient email(s) separated by commas (e.g. data-team@company.com)."
                },
                "subject": {
                    "type": "string",
                    "title": "Email Subject",
                    "default": "Pipeline Execution Report - Success",
                    "description": "Email subject line."
                },
                "body": {
                    "type": "string",
                    "title": "Email Body Text",
                    "default": "Your visual ML pipeline execution has finished successfully.",
                    "description": "Plain text or HTML body message."
                },
                "attach_csv": {
                    "type": "boolean",
                    "title": "Attach Data as CSV",
                    "default": False,
                    "description": "If enabled, attaches incoming rows as a CSV file attachment."
                },
                "attach_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "title": "Attach Columns",
                    "default": [],
                    "description": "Columns to put in the CSV, in order. Empty: all columns except internal ones (next_node_id, execution_mode, provider_used, route_source, ...)."
                },
                "demo_mode": {
                    "type": "boolean",
                    "title": "Demo Mode (simulate when no SMTP login)",
                    "default": False,
                    "description": "On: without SMTP user / app password the node succeeds and reports SIMULATED. Off: the node fails, so a missing setup is never mistaken for a sent email."
                },
                "fail_on_error": {
                    "type": "boolean",
                    "title": "Fail Node on Send Error",
                    "default": True,
                    "description": "On: an SMTP error fails the node (and the run). Off: the node succeeds with delivery_status FAILED."
                },
                "smtp_host": {
                    "type": "string",
                    "title": "SMTP Host (Optional)",
                    "default": "smtp.gmail.com",
                    "description": 'Outgoing SMTP server hostname (e.g. smtp.gmail.com).'
                },
                "smtp_port": {
                    "type": "integer",
                    "title": "SMTP Port",
                    "default": 587,
                    "description": 'SMTP connection port (typically 587 for TLS or 465 for SSL).'
                },
                "smtp_user": {
                    "type": "string",
                    "title": "Sender Email / Username",
                    "description": 'Email address used to authenticate with the SMTP server.'
                },
                "smtp_password": {
                    "type": "string",
                    "title": "App Password (SMTP)",
                    "description": "Google App Password generated from your Google Account settings."
                }
            },
            "required": ["to_email", "subject", "body"]
        }

    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        to_email = str(config.get("to_email", "")).strip()
        subject = config.get("subject", "Pipeline Update")
        body = config.get("body", "Execution finished.")
        attach_csv = bool(config.get("attach_csv", False))
        smtp_user = str(config.get("smtp_user") or "").strip()
        smtp_pass = str(config.get("smtp_password") or "").strip()
        smtp_host = str(config.get("smtp_host") or "").strip() or "smtp.gmail.com"
        raw_port = config.get("smtp_port")
        smtp_port = int(raw_port) if raw_port and str(raw_port).strip().isdigit() else 587

        df = inputs.get("dataframe")
        if df is None and context and isinstance(context, dict):
            df = context.get("dataframe")

        demo_mode = bool(config.get("demo_mode", False))
        fail_on_error = bool(config.get("fail_on_error", True))

        delivery_status = "SIMULATED"
        status_msg = f"Email simulated to {to_email} (No SMTP credentials configured)."
        if not (smtp_user and smtp_pass and to_email) and not demo_mode:
            missing = [n for n, v in (("recipient", to_email), ("sender email", smtp_user), ("app password", smtp_pass)) if not v]
            raise ValueError(
                f"Gmail: no {', '.join(missing)} set, so nothing was sent. Add them in the node settings "
                "(or a saved credential), or turn on Demo Mode to simulate."
            )
        attach_df = attachment_frame(df, config.get("attach_columns")) if (attach_csv and df is not None) else None

        if smtp_user and smtp_pass and to_email:
            server = None
            try:
                msg = MIMEMultipart()
                msg["From"] = smtp_user
                msg["To"] = to_email
                msg["Subject"] = subject
                msg.attach(MIMEText(body, "html" if "<" in body and ">" in body else "plain"))

                if attach_df is not None:
                    csv_buffer = io.StringIO()
                    attach_df.to_csv(csv_buffer, index=False)
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(csv_buffer.getvalue().encode("utf-8"))
                    encoders.encode_base64(part)
                    part.add_header("Content-Disposition", "attachment; filename=\"pipeline_data.csv\"")
                    msg.attach(part)

                # Auto-detect SSL port (465) vs STARTTLS (587 / 25)
                if smtp_port == 465 or "ssl" in smtp_host.lower():
                    server = smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=15)
                    server.ehlo()
                else:
                    server = smtplib.SMTP(smtp_host, smtp_port, timeout=15)
                    server.ehlo()
                    server.starttls()
                    server.ehlo()

                server.login(smtp_user, smtp_pass)
                server.send_message(msg)

                delivery_status = "SENT"
                status_msg = f"Email successfully sent to {to_email}."
            except smtplib.SMTPAuthenticationError as auth_err:
                logger.warning(f"Gmail SMTP authentication failed: {auth_err}")
                delivery_status = "FAILED"
                status_msg = "SMTP Authentication Failed: Please ensure 2-Step Verification is active on your Google account and you are using a 16-character App Password (not your regular personal password)."
            except Exception as e:
                logger.warning(f"Gmail send failed: {e}")
                delivery_status = "FAILED"
                status_msg = f"SMTP error: {str(e)}"
            finally:
                if server is not None:
                    try:
                        server.quit()
                    except Exception:
                        try:
                            server.close()
                        except Exception:
                            pass

        if delivery_status == "FAILED" and fail_on_error:
            raise RuntimeError(f"Gmail: {status_msg}")

        result = {
            "output_summary": {
                "title": "Gmail Notification",
                "message": status_msg,
                "status": delivery_status
            },
            "metrics": {
                "recipient": to_email,
                "delivery_status": delivery_status,
                "notification_type": "gmail"
            }
        }
        if df is not None:
            result["dataframe"] = df

        return result
