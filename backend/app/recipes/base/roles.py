"""
Pipeline roles of recipes: where a recipe can sit in a pipeline.

  source       brings data into a pipeline (no upstream table needed): uploads, connectors,
               model data, triggers, Manual Data Entry, and integrations that read records
  step         works on the table that flows into it (cleaning, agents, training, ...)
  destination  sends or writes data out (email, chat, export, notifications)
  canvas       notes and layout on the canvas; never part of a run

A recipe can have more than one role (Google Sheets reads and writes). The rules below derive
roles from what the registry already knows (inputs, category, subgroup); the explicit table
covers recipes the rules cannot tell apart, mainly Apps & Integrations, which all accept an
input table whether they read or send.
"""
from typing import Any, Dict, List

SOURCE, STEP, DESTINATION, CANVAS = "source", "step", "destination", "canvas"

EXPLICIT_ROLES: Dict[str, List[str]] = {
    # Send / notify only
    "gmail": [DESTINATION],
    "slack": [DESTINATION],
    "discord": [DESTINATION],
    "telegram": [DESTINATION],
    "ms_teams_notifier": [DESTINATION],
    "sms_sender": [DESTINATION],
    "push_notification_sender": [DESTINATION],
    "twilio_connector": [DESTINATION],
    # Read and write
    "google_sheets": [SOURCE, DESTINATION],     # read / append / overwrite
    "google_drive": [SOURCE, DESTINATION],      # download / upload
    "google_calendar_connector": [SOURCE, DESTINATION],  # events / create event
    "rest_graphql_caller": [SOURCE, STEP, DESTINATION],  # GET / POST / PUT ...
    # Read records from a SaaS app or a public API
    "salesforce_connector": [SOURCE],
    "hubspot_connector": [SOURCE],
    "zendesk_connector": [SOURCE],
    "freshdesk_connector": [SOURCE],
    "intercom_connector": [SOURCE],
    "stripe_connector": [SOURCE],
    "shopify_connector": [SOURCE],
    "google_ads_connector": [SOURCE],
    "dataforseo_connector": [SOURCE],
    "meta_ads_connector": [SOURCE],
    "jira_connector": [SOURCE],
    "linear_connector": [SOURCE],
    "asana_connector": [SOURCE],
    "github_connector": [SOURCE],
    "gitlab_connector": [SOURCE],
    "outlook_calendar_connector": [SOURCE],
    "onedrive_sync": [SOURCE],
    "dropbox_sync": [SOURCE],
    "airtable_connector": [SOURCE],
    "notion_connector": [SOURCE],
    "twitter_connector": [SOURCE],
    "reddit_connector": [SOURCE],
    "linkedin_connector": [SOURCE],
    "news_api": [SOURCE],
    "rss_news_reader": [SOURCE],
    "open_data_api": [SOURCE],
    "openweathermap": [SOURCE, STEP],          # also adds weather to rows
    "stock_market_api": [SOURCE, STEP],
    "currency_exchange_api": [SOURCE, STEP],   # rates, or convert upstream amounts
    # Add columns to the rows that flow in
    "google_maps_connector": [STEP],
    "mapbox_connector": [STEP],
    # Triggers that accept an input table are still where a run starts
    "email_trigger_imap": [SOURCE],
    # Inputs anchor of a sub-workflow: fed by the parent workflow, not a data source for a new pipeline
    "workflow_start": [STEP],
}


def recipe_roles(meta: Any) -> List[str]:
    """Roles for one recipe's metadata (RecipeMetadata or anything with the same fields)."""
    rid = getattr(meta, "recipe_id", "")
    if rid in EXPLICIT_ROLES:
        return list(EXPLICIT_ROLES[rid])
    category = str(getattr(meta, "category", "") or "").lower()
    subgroup = str(getattr(meta, "subgroup", "") or "").lower()
    group = str(getattr(meta, "group", "") or "").lower()
    if category == "canvas" or group == "canvas tools":
        return [CANVAS]
    if subgroup == "output":
        return [DESTINATION]
    if category in ("ingestion", "triggers") or subgroup == "triggers":
        return [SOURCE]
    if not (getattr(meta, "input_types", None) or []):
        return [SOURCE]
    return [STEP]
