from typing import Dict, List, Optional, Tuple
from backend.app.recipes.base.recipe import BaseRecipe, RecipeMetadata
from backend.app.core.exceptions import NotFoundException, ValidationException
from backend.app.core.logging import logger


_RECIPE_GROUPS: Dict[str, Tuple[str, str]] = {
    "speech_ingestion": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "webhook_trigger": ("Ingestion & Orchestration", "Triggers"),
    "cron_trigger": ("Ingestion & Orchestration", "Triggers"),
    "email_trigger_imap": ("Ingestion & Orchestration", "Triggers"),
    "telegram_trigger": ("Ingestion & Orchestration", "Triggers"),
    "teams_trigger": ("Ingestion & Orchestration", "Triggers"),
    "csv_loader": ("Ingestion & Orchestration", "Load"),
    "manual_data_entry": ("Ingestion & Orchestration", "Load"),
    "export_writer": ("Ingestion & Orchestration", "Output"),
    "notifications": ("Ingestion & Orchestration", "Output"),
    "api_response_endpoint": ("Ingestion & Orchestration", "Output"),
    "dataset_join": ("Data Preparation & Transformation", "Combine/Structure"),
    "column_selector": ("Data Preparation & Transformation", "Combine/Structure"),
    "select_rename_reorder": ("Data Preparation & Transformation", "Combine/Structure"),
    "json_xml_flattener_nester": ("Data Preparation & Transformation", "Combine/Structure"),
    "hierarchical_tree_flattener": ("Data Preparation & Transformation", "Combine/Structure"),
    "cross_tab_generator": ("Data Preparation & Transformation", "Combine/Structure"),
    "sampling_operator": ("Data Preparation & Transformation", "Combine/Structure"),
    "data_type_converter": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "duplicate_remover": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "fuzzy_match_deduplication": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "semantic_deduplication": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "category_sanitizer": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "missing_value_imputer": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "outlier_handler": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "replace_value": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "regex_replace_extract": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "parse_date": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "timezone_converter": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "phone_number_validator": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "email_domain_validator": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "data_profiling_report": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "schema_contract_validation": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "data_guardrails": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "data_anonymization_differential_privacy": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "compliance_tokenization": ("Data Preparation & Transformation", "Cleanup & Quality"),
    "formula_calculator": ("Data Preparation & Transformation", "Feature Engineering"),
    "geocode_distance_calculator": ("Data Preparation & Transformation", "Feature Engineering"),
    "business_day_holiday_calculator": ("Data Preparation & Transformation", "Feature Engineering"),
    "currency_unit_normalizer": ("Data Preparation & Transformation", "Feature Engineering"),
    "address_parser_standardizer": ("Data Preparation & Transformation", "Feature Engineering"),
    "date_range_expander": ("Data Preparation & Transformation", "Feature Engineering"),
    "correlation_filter": ("Data Preparation & Transformation", "Feature Engineering"),
    "variance_filter": ("Data Preparation & Transformation", "Feature Engineering"),
    "feature_selector": ("Data Preparation & Transformation", "Feature Engineering"),
    "feature_scaler": ("Data Preparation & Transformation", "Feature Engineering"),
    "categorical_encoder": ("Data Preparation & Transformation", "Feature Engineering"),
    "class_imbalance_resampler": ("Data Preparation & Transformation", "Feature Engineering"),
    "text_preprocessor": ("Data Preparation & Transformation", "NLP/Text"),
    "text_vectorizer": ("Data Preparation & Transformation", "NLP/Text"),
    "sentiment_analysis": ("Data Preparation & Transformation", "NLP/Text"),
    "text_translation": ("Data Preparation & Transformation", "NLP/Text"),
    "translation": ("Data Preparation & Transformation", "NLP/Text"),
    "text_summarization": ("Data Preparation & Transformation", "NLP/Text"),
    "summarization": ("Data Preparation & Transformation", "NLP/Text"),
    "pii_entity_masking": ("Data Preparation & Transformation", "NLP/Text"),
    "document_parsing": ("Data Preparation & Transformation", "NLP/Text"),
    "train_test_split": ("Data Preparation & Transformation", "Splitting"),
    "stratified_split": ("Data Preparation & Transformation", "Splitting"),
    "time_series_split": ("Data Preparation & Transformation", "Splitting"),
    "walk_forward_split": ("Data Preparation & Transformation", "Splitting"),
    "xgboost_trainer": ("Modeling", "Supervised — Tree Ensembles"),
    "random_forest_trainer": ("Modeling", "Supervised — Tree Ensembles"),
    "lightgbm_trainer": ("Modeling", "Supervised — Tree Ensembles"),
    "catboost_trainer": ("Modeling", "Supervised — Tree Ensembles"),
    "model_calibration": ("Modeling", "Deep Learning / AutoML"),
    "ensemble_stacker": ("Modeling", "Deep Learning / AutoML"),
    "hyperparameter_tuner": ("Modeling", "Deep Learning / AutoML"),
    "automl_search": ("Modeling", "Deep Learning / AutoML"),
    "neural_network_trainer": ("Modeling", "Deep Learning / AutoML"),
    "linear_trainer": ("Modeling", "Supervised — Linear"),
    "lag_feature_engineering": ("Modeling", "Forecasting"),
    "prophet_forecaster": ("Modeling", "Forecasting"),
    "arima_forecaster": ("Modeling", "Forecasting"),
    "isolation_forest": ("Modeling", "Anomaly Detection"),
    "statistical_guardrail": ("Modeling", "Anomaly Detection"),
    "model_evaluator": ("Evaluation & Governance", "Evaluation"),
    "ab_testing_framework": ("Evaluation & Governance", "Evaluation"),
    "bayesian_ab_estimator": ("Evaluation & Governance", "Evaluation"),
    "champion_challenger": ("Evaluation & Governance", "Evaluation"),
    "bias_fairness_audit": ("Evaluation & Governance", "Fairness & Compliance"),
    "fairness_slicing_report": ("Evaluation & Governance", "Fairness & Compliance"),
    "audit_log_exporter": ("Evaluation & Governance", "Fairness & Compliance"),
    "model_card_generator": ("Evaluation & Governance", "Fairness & Compliance"),
    "model_explainability": ("Modeling", "Specialized Models"),
    "shap_explainer": ("Modeling", "Specialized Models"),
    "survival_model": ("Modeling", "Specialized Models"),
    "recommendation_engine": ("Modeling", "Specialized Models"),
    "next_best_offer": ("Modeling", "Specialized Models"),
    "graph_network_analysis": ("Modeling", "Specialized Models"),
    "object_detection": ("Modeling", "Computer Vision & Audio"),
    "image_classifier": ("Modeling", "Computer Vision & Audio"),
    "ocr": ("Modeling", "Computer Vision & Audio"),
    "image_embedding_generator": ("Modeling", "Computer Vision & Audio"),
    "video_object_tracking": ("Modeling", "Computer Vision & Audio"),
    "object_removal": ("Modeling", "Computer Vision & Audio"),
    "speech_to_text": ("Modeling", "Computer Vision & Audio"),
    "text_to_speech": ("Modeling", "Computer Vision & Audio"),
    "mlflow_tracker": ("Evaluation & Governance", "Tracking & Registry"),

    # Flow Control
    "if_condition": ("Flow Control", "Routing & Branching"),
    "row_filter": ("Flow Control", "Filter"),
    "switch": ("Flow Control", "Routing & Branching"),
    "merge": ("Flow Control", "Combine"),
    "loop": ("Flow Control", "Iteration"),
    "delay": ("Flow Control", "Timing"),
    "sql_step": ("Data Preparation & Transformation", "Custom Logic"),
    "custom_python_step": ("Data Preparation & Transformation", "Custom Logic"),
    "limit": ("Data Preparation & Transformation", "Combine/Structure"),
    "sort": ("Data Preparation & Transformation", "Combine/Structure"),
    "aggregate": ("Data Preparation & Transformation", "Combine/Structure"),
    "combine": ("Data Preparation & Transformation", "Combine/Structure"),
    "pivot": ("Data Preparation & Transformation", "Combine/Structure"),

    # Apps / Integrations
    "slack": ("Apps & Integrations", "Communication"),
    "discord": ("Apps & Integrations", "Communication"),
    "telegram": ("Apps & Integrations", "Communication"),
    "gmail": ("Apps & Integrations", "Email & Notification"),
    "google_sheets": ("Apps & Integrations", "Google Workspace"),
    "google_drive": ("Apps & Integrations", "Google Workspace"),
    "openweathermap": ("Apps & Integrations", "External APIs"),
    "stock_market_api": ("Apps & Integrations", "Market & Reference Data"),
    "currency_exchange_api": ("Apps & Integrations", "Market & Reference Data"),
    "news_api": ("Apps & Integrations", "Market & Reference Data"),
    "rss_news_reader": ("Apps & Integrations", "Market & Reference Data"),
    "open_data_api": ("Apps & Integrations", "Market & Reference Data"),
    "twitter_connector": ("Apps & Integrations", "Social & Comms"),
    "reddit_connector": ("Apps & Integrations", "Social & Comms"),
    "linkedin_connector": ("Apps & Integrations", "Social & Comms"),
    "ms_teams_notifier": ("Apps & Integrations", "Communication"),
    "sms_sender": ("Apps & Integrations", "Social & Comms"),
    "push_notification_sender": ("Apps & Integrations", "Social & Comms"),
    "twilio_connector": ("Apps & Integrations", "Social & Comms"),
    "google_maps_connector": ("Apps & Integrations", "Maps & Location"),
    "mapbox_connector": ("Apps & Integrations", "Maps & Location"),
    "salesforce_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "hubspot_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "zendesk_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "freshdesk_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "intercom_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "stripe_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "shopify_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "google_ads_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "dataforseo_connector": ("Apps & Integrations", "Market & Reference Data"),
    "meta_ads_connector": ("Apps & Integrations", "CRM / Support / Business"),
    "jira_connector": ("Apps & Integrations", "Project & Dev Tools"),
    "linear_connector": ("Apps & Integrations", "Project & Dev Tools"),
    "asana_connector": ("Apps & Integrations", "Project & Dev Tools"),
    "github_connector": ("Apps & Integrations", "Project & Dev Tools"),
    "gitlab_connector": ("Apps & Integrations", "Project & Dev Tools"),
    "google_calendar_connector": ("Apps & Integrations", "Productivity & Files"),
    "outlook_calendar_connector": ("Apps & Integrations", "Productivity & Files"),
    "onedrive_sync": ("Apps & Integrations", "Productivity & Files"),
    "dropbox_sync": ("Apps & Integrations", "Productivity & Files"),
    "airtable_connector": ("Apps & Integrations", "Productivity & Files"),
    "notion_connector": ("Apps & Integrations", "Productivity & Files"),
    "rest_graphql_caller": ("Apps & Integrations", "Generic"),
    "postgresql_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "mysql_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "mongodb_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "snowflake_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "bigquery_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "redshift_connector": ("Ingestion & Orchestration", "Database & Warehouse Connectors"),
    "s3_data_lake_connector": ("Ingestion & Orchestration", "Data Lake & Object Storage"),
    "azure_data_lake_connector": ("Ingestion & Orchestration", "Data Lake & Object Storage"),
    "gcs_connector": ("Ingestion & Orchestration", "Cloud Storage Connectors"),
    "kafka_consumer": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "rabbitmq_consumer": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "mqtt_iot_stream": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "websocket_listener": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "event_bus_publisher": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "cdc_ingestion": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "cdc_replicator": ("Ingestion & Orchestration", "Streaming & Change Data"),
    "ftp_sftp_watcher": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "file_system_watcher": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "email_attachment_extractor": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "web_scraper": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "rss_atom_aggregator": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "archive_unpacker": ("Ingestion & Orchestration", "File & Web Ingestion"),
    "sub_pipeline_call": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "retry_error_handler": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "batch_scheduler": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "dead_letter_queue": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "workflow_start": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "workflow_end": ("Ingestion & Orchestration", "Control Flow & Reliability"),
    "add_workflow": ("Ingestion & Orchestration", "Control Flow & Reliability"),

    # Unsupervised & Dimensionality Reduction
    "clustering": ("Modeling", "Unsupervised & Dimensionality Reduction"),
    "pca": ("Modeling", "Unsupervised & Dimensionality Reduction"),
    "umap": ("Modeling", "Unsupervised & Dimensionality Reduction"),
    "tsne": ("Modeling", "Unsupervised & Dimensionality Reduction"),
    "association_rule_mining": ("Modeling", "Unsupervised & Dimensionality Reduction"),

    # Deployment & Monitoring
    "model_serving_endpoint": ("Evaluation & Governance", "Deployment & Monitoring"),
    "model_drift_monitor": ("Evaluation & Governance", "Deployment & Monitoring"),
    "data_drift_detector": ("Evaluation & Governance", "Deployment & Monitoring"),
    "rollback_trigger": ("Evaluation & Governance", "Deployment & Monitoring"),
    "cost_latency_monitor": ("Evaluation & Governance", "Deployment & Monitoring"),
    "cost_attribution_report": ("Evaluation & Governance", "Deployment & Monitoring"),

    # Agents & LLM Orchestration
    "prompt_template_manager": ("Agents & LLM Orchestration", "Prompt & Memory Management"),
    "conversation_memory": ("Agents & LLM Orchestration", "Prompt & Memory Management"),
    "structured_output_enforcer": ("Agents & LLM Orchestration", "Prompt & Memory Management"),
    "embedding_generator": ("Agents & LLM Orchestration", "RAG & Retrieval"),
    "vector_db_indexer": ("Agents & LLM Orchestration", "RAG & Retrieval"),
    "rag_pipeline": ("Agents & LLM Orchestration", "RAG & Retrieval"),
    "agent_guardrail": ("Agents & LLM Orchestration", "Governance & Ops"),
    "cost_aware_model_router": ("Agents & LLM Orchestration", "Governance & Ops"),
    "llm_evaluation": ("Agents & LLM Orchestration", "Governance & Ops"),
    "fine_tuning_trigger": ("Agents & LLM Orchestration", "Governance & Ops"),
    "llm_agent": ("Agents & LLM Orchestration", "Core Agents"),
    "multi_agent_orchestrator": ("Agents & LLM Orchestration", "Core Agents"),
    "agent_handoff_router": ("Agents & LLM Orchestration", "Core Agents"),
    "web_browsing_agent": ("Agents & LLM Orchestration", "Core Agents"),
    "document_qa_agent": ("Agents & LLM Orchestration", "Core Agents"),
    "multimodal_agent": ("Agents & LLM Orchestration", "Core Agents"),
    "code_execution_sandbox": ("Agents & LLM Orchestration", "Core Agents"),
    "chatbot_endpoint": ("Agents & LLM Orchestration", "Core Agents"),
    "voice_ai_agent": ("Agents & LLM Orchestration", "Core Agents"),

    # Canvas Tools
    "canvas_note": ("Canvas Tools", "Documentation & Layout"),
    "canvas_group": ("Canvas Tools", "Documentation & Layout"),
    "canvas_comments": ("Canvas Tools", "Documentation & Layout"),
    "chart_visualization": ("Canvas Tools", "Visualization"),
    "version_snapshot": ("Canvas Tools", "Versioning & Reuse"),
    "template_macro_library": ("Canvas Tools", "Versioning & Reuse"),
    "pipeline_diff_viewer": ("Canvas Tools", "Versioning & Reuse"),
    "readonly_pipeline_snapshot": ("Canvas Tools", "Versioning & Reuse"),
    "secrets_manager_block": ("Canvas Tools", "Configuration"),
    "parameter_sweep_runner": ("Canvas Tools", "Configuration"),

    # Reporting & Delivery
    "scheduled_report_generator": ("Reporting & Delivery", "Reports & Alerts"),
    "dashboard_publisher": ("Reporting & Delivery", "Reports & Alerts"),
    "threshold_alert_monitor": ("Reporting & Delivery", "Reports & Alerts"),
    "bi_tool_export": ("Reporting & Delivery", "Reports & Alerts"),

    # Security & Access
    "row_level_access_control": ("Security & Access", "Access & Audit"),
    "audit_trail_logger": ("Security & Access", "Access & Audit"),
    "credential_rotation_manager": ("Security & Access", "Access & Audit"),
    "encryption_toggle": ("Security & Access", "Access & Audit"),
}




class RecipeRegistry:
    def __init__(self):
        self._recipes: Dict[str, BaseRecipe] = {}
        # Recipes hidden in the 'workflow_recipes' table (is_active = false); see backend/app/recipes/catalog.py
        self._inactive: set = set()
        # From workflow_recipes: connector_types id per recipe, and rows that have no code ("coming soon")
        self._connector_ids: Dict[str, int] = {}
        self._table_only: Dict[str, RecipeMetadata] = {}
        self._aliases: Dict[str, str] = {
            "translation": "text_translation",
            "summarization": "text_summarization",
            "classification_evaluator": "model_evaluator",
            "regression_evaluator": "model_evaluator",
            "model_governance_card": "mlflow_tracker",
            "governance_card": "mlflow_tracker",
            "if_else": "if_condition",
            "filter": "row_filter",
            "wait": "delay",
            "email": "gmail",
            "weather": "openweathermap",
            "union": "merge",
            "imap": "email_trigger_imap",
            "imap_trigger": "email_trigger_imap",
            "email_trigger": "email_trigger_imap",
            "drift_monitoring_operator": "model_drift_monitor",
            "drift_operator": "model_drift_monitor",
            "model_drift_operator": "model_drift_monitor",
            "drift_monitor": "model_drift_monitor",
            "performance_drift_operator": "model_drift_monitor",
            "model_serving": "model_serving_endpoint",
            "serving_endpoint": "model_serving_endpoint",
            "input_drift_detector": "data_drift_detector",
            "data_drift": "data_drift_detector",
            "cost_latency": "cost_latency_monitor",
            "latency_monitor": "cost_latency_monitor",
            "cost_attribution": "cost_attribution_report",
            "finops_report": "cost_attribution_report",
            "ab_testing": "ab_testing_framework",
            "ab_test": "ab_testing_framework",
            "experiment_framework": "ab_testing_framework",
            "champion_challenger_comparison": "champion_challenger",
            "champion_vs_challenger": "champion_challenger",
            "forex": "currency_exchange_api",
            "exchange_rate": "currency_exchange_api",
            "fx": "currency_exchange_api",
            "news": "news_api",
            "newsapi": "news_api",
            "news_feed": "news_api",
            "headlines": "news_api",
            "open_data": "open_data_api",
            "government_data": "open_data_api",
            "gov_data": "open_data_api",
            "public_data": "open_data_api",
            "data_gov": "open_data_api",
            "twitter_x_connector": "twitter_connector",
            "select_columns": "select_rename_reorder",
            "fuzzy_deduplication": "fuzzy_match_deduplication",
            "schema_validation": "schema_contract_validation",
            "guardrails_validation": "data_guardrails",
            "geo_distance_calculator": "geocode_distance_calculator",
            "business_day_calculator": "business_day_holiday_calculator",
            "address_parser": "address_parser_standardizer",
            "json_xml_flattener": "json_xml_flattener_nester",
            "hierarchy_flattener": "hierarchical_tree_flattener",
            "crosstab_generator": "cross_tab_generator",
            "differential_privacy_anonymizer": "data_anonymization_differential_privacy",
            "twitter": "twitter_connector",
            "x_connector": "twitter_connector",
            "x": "twitter_connector",
            "reddit": "reddit_connector",
            "linkedin": "linkedin_connector",
            "salesforce": "salesforce_connector",
            "sfdc": "salesforce_connector",
            "hubspot": "hubspot_connector",
            "zendesk": "zendesk_connector",
            "freshdesk": "freshdesk_connector",
            "intercom": "intercom_connector",
            "stripe": "stripe_connector",
            "shopify": "shopify_connector",
            "google_ads": "google_ads_connector",
            "meta_ads": "meta_ads_connector",
            "jira": "jira_connector",
            "linear": "linear_connector",
            "asana": "asana_connector",
            "github": "github_connector",
            "gitlab": "gitlab_connector",
            "google_calendar": "google_calendar_connector",
            "gcal": "google_calendar_connector",
            "outlook_calendar": "outlook_calendar_connector",
            "outlook": "outlook_calendar_connector",
            "onedrive": "onedrive_sync",
            "dropbox": "dropbox_sync",
            "airtable": "airtable_connector",
            "notion": "notion_connector",
            "generic_api": "rest_graphql_caller",
            "rest_api": "rest_graphql_caller",
            "graphql_api": "rest_graphql_caller",
            "rest_graphql": "rest_graphql_caller",
            "rest_caller": "rest_graphql_caller",
            "graphql_caller": "rest_graphql_caller",
            "api_caller": "rest_graphql_caller",
            "facebook_ads": "meta_ads_connector",
            "meta": "meta_ads_connector",
            "msteams": "ms_teams_notifier",
            "teams": "ms_teams_notifier",
            "msteams_trigger": "teams_trigger",
            "teams_bot": "teams_trigger",
            "ms_teams_trigger": "teams_trigger",
            "twilio": "twilio_connector",
            "google_maps": "google_maps_connector",
            "mapbox": "mapbox_connector",
            "postgres": "postgresql_connector",
            "postgresql": "postgresql_connector",
            "postgres_connector": "postgresql_connector",
            "mysql": "mysql_connector",
            "mariadb": "mysql_connector",
            "mariadb_connector": "mysql_connector",
            "mongo": "mongodb_connector",
            "mongodb": "mongodb_connector",
            "mongo_connector": "mongodb_connector",
            "snowflake": "snowflake_connector",
            "snowflake_dw": "snowflake_connector",
            "bigquery": "bigquery_connector",
            "google_bigquery": "bigquery_connector",
            "gcp_bigquery": "bigquery_connector",
            "redshift": "redshift_connector",
            "amazon_redshift": "redshift_connector",
            "aws_redshift": "redshift_connector",
            "s3": "s3_data_lake_connector",
            "s3_connector": "s3_data_lake_connector",
            "s3_lake": "s3_data_lake_connector",
            "amazon_s3": "s3_data_lake_connector",
            "azure_blob": "azure_data_lake_connector",
            "azure_blob_connector": "azure_data_lake_connector",
            "adls": "azure_data_lake_connector",
            "adls_connector": "azure_data_lake_connector",
            "azure_data_lake": "azure_data_lake_connector",
            "gcs": "gcs_connector",
            "google_cloud_storage": "gcs_connector",
            "google_storage": "gcs_connector",
            "gcs_lake": "gcs_connector",
            "kafka": "kafka_consumer",
            "kafka_stream": "kafka_consumer",
            "rabbitmq": "rabbitmq_consumer",
            "rabbitmq_queue": "rabbitmq_consumer",
            "amqp": "rabbitmq_consumer",
            "mqtt": "mqtt_iot_stream",
            "mqtt_stream": "mqtt_iot_stream",
            "iot_stream": "mqtt_iot_stream",
            "websocket": "websocket_listener",
            "ws_stream": "websocket_listener",
            "event_bus": "event_bus_publisher",
            "event_publisher": "event_bus_publisher",
            "kafka_publisher": "event_bus_publisher",
            "cdc": "cdc_ingestion",
            "change_data_capture": "cdc_ingestion",
            "debezium": "cdc_ingestion",
            "debezium_cdc": "cdc_ingestion",
            "cdc_stream": "cdc_ingestion",
            "replicator": "cdc_replicator",
            "database_replicator": "cdc_replicator",
            "cdc_sync": "cdc_replicator",
            "db_replicator": "cdc_replicator",
            "missing_values": "missing_value_imputer",
            "scaling": "feature_scaler",
            "embeddings": "embedding_generator",
            "vector_embedder": "embedding_generator",
            "vector_search": "vector_db_indexer",
            "vector_index": "vector_db_indexer",
            "rag": "rag_pipeline",
            "retrieval_pipeline": "rag_pipeline",
            "guardrail": "agent_guardrail",
            "moderation": "agent_guardrail",
            "guardrails_validator": "data_guardrails",
            "schema_contract_validator": "schema_contract_validation",
            "model_router": "cost_aware_model_router",
            "llm_eval": "llm_evaluation",
            "groundedness_scorer": "llm_evaluation",
            "fine_tuning": "fine_tuning_trigger",
            "fine_tune": "fine_tuning_trigger",
            "agent": "llm_agent",
            "react_agent": "llm_agent",
            "orchestrator": "multi_agent_orchestrator",
            "multi_agent": "multi_agent_orchestrator",
            "handoff_router": "agent_handoff_router",
            "agent_handoff": "agent_handoff_router",
            "web_agent": "web_browsing_agent",
            "web_browse": "web_browsing_agent",
            "doc_qa": "document_qa_agent",
            "multimodal": "multimodal_agent",
            "code_sandbox": "code_execution_sandbox",
            "python_sandbox": "code_execution_sandbox",
            "chatbot": "chatbot_endpoint",
            "shap": "model_explainability",
            "lime": "model_explainability",
            "explainability": "model_explainability",
            "feature_attribution": "model_explainability",
            "shap_explainer": "model_explainability",
            "calibration": "model_calibration",
            "platt_scaling": "model_calibration",
            "isotonic_regression": "model_calibration",
            "calibrator": "model_calibration",
            "stacking": "ensemble_stacker",
            "stacker": "ensemble_stacker",
            "stacking_classifier": "ensemble_stacker",
            "stacking_regressor": "ensemble_stacker",
            "ensemble_stacking": "ensemble_stacker",
            "optuna": "hyperparameter_tuner",
            "hyperparameter_tuning": "hyperparameter_tuner",
            "bayesian_optimization": "hyperparameter_tuner",
            "grid_search": "hyperparameter_tuner",
            "random_search": "hyperparameter_tuner",
            "tuner": "hyperparameter_tuner",
            "automl": "automl_search",
            "model_tournament": "automl_search",
            "algorithm_selection": "automl_search",
            "auto_ml": "automl_search",
            "automl_classifier": "automl_search",
            "automl_regressor": "automl_search",
            "mlp": "neural_network_trainer",
            "mlp_classifier": "neural_network_trainer",
            "mlp_regressor": "neural_network_trainer",
            "neural_network": "neural_network_trainer",
            "feedforward_nn": "neural_network_trainer",
            "deep_learning_tabular": "neural_network_trainer",
            "survival": "survival_model",
            "cox_ph": "survival_model",
            "cox_proportional_hazards": "survival_model",
            "kaplan_meier": "survival_model",
            "survival_analysis": "survival_model",
            "time_to_event": "survival_model",
            "recommender": "recommendation_engine",
            "recommendations": "recommendation_engine",
            "collaborative_filtering": "recommendation_engine",
            "matrix_factorization": "recommendation_engine",
            "content_based_recommender": "recommendation_engine",
            "nbo": "next_best_offer",
            "nba": "next_best_offer",
            "next_best_action": "next_best_offer",
            "cross_sell_recommender": "next_best_offer",
            "market_basket_nbo": "next_best_offer",
            "bayesian_ab": "bayesian_ab_estimator",
            "bayesian_ab_test": "bayesian_ab_estimator",
            "bayesian_experimentation": "bayesian_ab_estimator",
            "expected_loss_ab": "bayesian_ab_estimator",
            "posterior_ab_estimator": "bayesian_ab_estimator",
            "graph_analysis": "graph_network_analysis",
            "network_analysis": "graph_network_analysis",
            "networkx": "graph_network_analysis",
            "pagerank": "graph_network_analysis",
            "community_detection": "graph_network_analysis",
            "graph_centrality": "graph_network_analysis",
            "graph_analytics": "graph_network_analysis",
            "api_endpoint": "api_response_endpoint",
            "webhook_response": "api_response_endpoint",
            "api_response": "api_response_endpoint",
            "flow_endpoint": "api_response_endpoint",
            "fairness_audit": "bias_fairness_audit",
            "bias_audit": "bias_fairness_audit",
            "disparate_impact": "bias_fairness_audit",
            "demographic_parity": "bias_fairness_audit",
            "equal_opportunity": "bias_fairness_audit",
            "fairness_slicing": "fairness_slicing_report",
            "demographic_slicing": "fairness_slicing_report",
            "slice_evaluator": "fairness_slicing_report",
            "model_slicing": "fairness_slicing_report",
            "performance_slicing": "fairness_slicing_report",
            "audit_log": "audit_log_exporter",
            "compliance_audit": "audit_log_exporter",
            "compliance_trail": "audit_log_exporter",
            "audit_exporter": "audit_log_exporter",
            "lineage_exporter": "audit_log_exporter",
            "model_card": "model_card_generator",
            "model_cards": "model_card_generator",
            "model_documentation": "model_card_generator",
            "model_card_report": "model_card_generator",
            "mitchell_model_card": "model_card_generator",

            # Canvas Tools Aliases
            "note": "canvas_note",
            "canvas_annotation": "canvas_note",
            "group": "canvas_group",
            "visual_grouping": "canvas_group",
            "comments": "canvas_comments",
            "comment_threads": "canvas_comments",
            "chart": "chart_visualization",
            "chart_operator": "chart_visualization",
            "visualization": "chart_visualization",
            "snapshot": "version_snapshot",
            "version_checkpoint": "version_snapshot",
            "macro_library": "template_macro_library",
            "template_library": "template_macro_library",
            "macro": "template_macro_library",
            "diff_viewer": "pipeline_diff_viewer",
            "pipeline_diff": "pipeline_diff_viewer",
            "readonly_snapshot": "readonly_pipeline_snapshot",
            "shareable_pipeline": "readonly_pipeline_snapshot",
            "secrets_manager": "secrets_manager_block",
            "secrets_block": "secrets_manager_block",
            "parameter_sweep": "parameter_sweep_runner",
            "param_sweep": "parameter_sweep_runner",
            "manual_entry": "manual_data_entry",
            "manual_table": "manual_data_entry",
            "inline_data": "manual_data_entry",
            "editable_table": "manual_data_entry",
            "notification": "notifications",
            "pipeline_notification": "notifications",
            "alert_sink": "notifications",
            "webhook_notification": "notifications",
            "ftp_watcher": "ftp_sftp_watcher",
            "sftp_watcher": "ftp_sftp_watcher",
            "ftp_connector": "ftp_sftp_watcher",
            "sftp_connector": "ftp_sftp_watcher",
            "folder_watcher": "file_system_watcher",
            "directory_watcher": "file_system_watcher",
            "local_file_watcher": "file_system_watcher",
            "email_attachment": "email_attachment_extractor",
            "imap_attachment": "email_attachment_extractor",
            "email_extractor": "email_attachment_extractor",
            "html_table_extractor": "web_scraper",
            "html_scraper": "web_scraper",
            "page_scraper": "web_scraper",
            "rss_aggregator": "rss_atom_aggregator",
            "atom_aggregator": "rss_atom_aggregator",
            "feed_aggregator": "rss_atom_aggregator",
            "zip_unpacker": "archive_unpacker",
            "tar_unpacker": "archive_unpacker",
            "archive_extractor": "archive_unpacker",
            "sub_pipeline": "sub_pipeline_call",
            "call_pipeline": "sub_pipeline_call",
            "start_anchor": "workflow_start",
            "sub_process_start": "workflow_start",
            "workflow_input": "workflow_start",
            "end_anchor": "workflow_end",
            "sub_process_end": "workflow_end",
            "workflow_output": "workflow_end",
            "sub_workflow": "add_workflow",
            "sub_process": "add_workflow",
            "insert_workflow": "add_workflow",
            "call_sub_workflow": "add_workflow",
            "retry_wrapper": "retry_error_handler",
            "error_handler": "retry_error_handler",
            "retry_policy": "retry_error_handler",
            "dag_scheduler": "batch_scheduler",
            "job_scheduler": "batch_scheduler",
            "batch_orchestrator": "batch_scheduler",
            "dlq": "dead_letter_queue",
            "dlq_handler": "dead_letter_queue",
            "poison_pill_handler": "dead_letter_queue",
            "scheduled_report": "scheduled_report_generator",
            "report_generator": "scheduled_report_generator",
            "pdf_excel_report": "scheduled_report_generator",
            "dashboard_embed": "dashboard_publisher",
            "publish_dashboard": "dashboard_publisher",
            "threshold_monitor": "threshold_alert_monitor",
            "alert_monitor": "threshold_alert_monitor",
            "bi_export": "bi_tool_export",
            "tableau_export": "bi_tool_export",
            "powerbi_export": "bi_tool_export",
            "looker_export": "bi_tool_export",
            "rlac": "row_level_access_control",
            "row_access_control": "row_level_access_control",
            "row_level_security": "row_level_access_control",
            "audit_logger": "audit_trail_logger",
            "audit_trail": "audit_trail_logger",
            "credential_rotation": "credential_rotation_manager",
            "key_rotation": "credential_rotation_manager",
            "encryption": "encryption_toggle",
            "data_encryption": "encryption_toggle",
        }



    def register(self, recipe: BaseRecipe):
        self._recipes[recipe.recipe_id] = recipe
        logger.debug(f"Registered recipe: {recipe.recipe_id} ({recipe.name})")

    def set_inactive(self, recipe_ids) -> None:
        """Recipes hidden from the recipe list (from the 'workflow_recipes' table). They still run."""
        self._inactive = {str(r) for r in (recipe_ids or [])}

    def set_table_catalog(self, connector_ids: Dict[str, int], table_only: Dict[str, RecipeMetadata]) -> None:
        """
        From the workflow_recipes table: connector ids, and recipes that exist only in the table.
        Those are listed as "coming soon" (enabled: false) until a recipe class with the same
        recipe_id is written; they cannot run.
        """
        self._connector_ids = dict(connector_ids or {})
        self._table_only = dict(table_only or {})

    def code_metadata(self) -> List[RecipeMetadata]:
        """Every recipe the code defines (implemented + planned), hidden ones included, no table-only rows."""
        return [m for m in self.list_all(include_inactive=True) if m.recipe_id not in self._table_only]

    def inactive_ids(self) -> set:
        return set(self._inactive)

    def is_active(self, recipe_id: str) -> bool:
        return self._aliases.get(recipe_id, recipe_id) not in self._inactive

    def register_alias(self, alias: str, target_id: str):
        self._aliases[alias] = target_id
        logger.debug(f"Registered recipe alias: '{alias}' -> '{target_id}'")

    def _to_metadata_with_group(self, recipe: BaseRecipe) -> RecipeMetadata:
        meta = recipe.to_metadata()
        group, subgroup = _RECIPE_GROUPS.get(recipe.recipe_id, (None, None))
        meta.group = group
        meta.subgroup = subgroup
        meta.is_active = recipe.recipe_id not in self._inactive
        meta.connector_id = self._connector_ids.get(recipe.recipe_id)
        from backend.app.recipes.base.roles import recipe_roles
        meta.roles = recipe_roles(meta)
        if not meta.icon:
            from backend.app.recipes.base.icons import resolve_recipe_icon
            meta.icon, meta.icon_url = resolve_recipe_icon(
                recipe_id=recipe.recipe_id,
                category=recipe.category,
                existing_icon=getattr(recipe, "icon", None),
                existing_icon_url=getattr(recipe, "icon_url", None),
            )
        return meta

    def _planned(self) -> Dict[str, RecipeMetadata]:
        """
        Recipes that are not implemented yet (a registered class always wins): the planned list in
        code, then rows that exist only in the workflow_recipes table.
        """
        from backend.app.recipes.base.planned_recipes import PLANNED_RECIPES
        out = {
            rid: meta for rid, meta in PLANNED_RECIPES.items()
            if rid not in self._recipes and self._aliases.get(rid) not in self._recipes
        }
        for rid, meta in self._table_only.items():
            if rid not in out and rid not in self._recipes and self._aliases.get(rid) not in self._recipes:
                out[rid] = meta
        return out

    def get(self, recipe_id: str) -> BaseRecipe:
        """
        Returns an implemented (enabled) recipe. Everything that runs, tests,
        validates or auto-wires recipes goes through here, so planned recipes are
        refused in one place with a clear message.
        """
        resolved_id = self._aliases.get(recipe_id, recipe_id)
        if resolved_id not in self._recipes:
            planned = self._planned().get(resolved_id)
            if planned:
                raise ValidationException(
                    f"Recipe '{planned.name}' ({resolved_id}) is not available yet (coming soon). "
                    "Remove it from the workflow to run or test the pipeline."
                )
            raise NotFoundException("Recipe", recipe_id)
        return self._recipes[resolved_id]

    def has(self, recipe_id: str) -> bool:
        """True only for implemented (enabled) recipes."""
        resolved_id = self._aliases.get(recipe_id, recipe_id)
        return resolved_id in self._recipes

    def get_metadata(self, recipe_id: str) -> RecipeMetadata:
        """Metadata (with group/subgroup and 'enabled') for an enabled OR planned recipe."""
        resolved_id = self._aliases.get(recipe_id, recipe_id)
        if resolved_id in self._recipes:
            return self._to_metadata_with_group(self._recipes[resolved_id])
        planned = self._planned().get(resolved_id)
        if planned:
            return self._planned_with_status(planned)
        raise NotFoundException("Recipe", recipe_id)

    def _planned_with_status(self, meta: RecipeMetadata) -> RecipeMetadata:
        # copy: PLANNED_RECIPES entries are shared and must not be changed
        from backend.app.recipes.base.roles import recipe_roles
        return meta.model_copy(update={"is_active": meta.recipe_id not in self._inactive,
                                       "roles": recipe_roles(meta),
                                       "connector_id": self._connector_ids.get(meta.recipe_id),
                                       "parameters_schema": BaseRecipe.add_description_field(meta.parameters_schema)})

    def list_all(self, category: Optional[str] = None, enabled: Optional[bool] = None,
                 include_inactive: bool = False) -> List[RecipeMetadata]:
        """
        All recipes for the catalog: implemented ones ("enabled": true) followed by
        planned ones ("enabled": false). Optional filters: category, enabled.
        Recipes hidden in the 'workflow_recipes' table ("is_active": false) are left out unless
        include_inactive is True.
        """
        metas = [self._to_metadata_with_group(r) for r in self._recipes.values()]
        metas += [self._planned_with_status(m) for m in self._planned().values()]
        if not include_inactive:
            metas = [m for m in metas if m.is_active]
        if category:
            metas = [m for m in metas if m.category.lower() == category.lower()]
        if enabled is not None:
            metas = [m for m in metas if m.enabled == enabled]
        return metas

    def list_available(self, category: Optional[str] = None) -> List[RecipeMetadata]:
        """
        What users can place on the canvas: recipes implemented in code and active in the
        workflow_recipes table. Planned / table-only ("coming soon") recipes are left out.
        """
        return self.list_all(category=category, enabled=True)

    def get_categories(self) -> List[str]:
        return sorted({m.category for m in self.list_available()})


recipe_registry = RecipeRegistry()