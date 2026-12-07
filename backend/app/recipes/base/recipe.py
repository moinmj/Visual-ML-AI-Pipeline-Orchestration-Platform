from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from pydantic import BaseModel


class RecipePort(BaseModel):
    id: str
    label: str
    type: str = "dataframe"
    required: bool = True
    max_connections: Optional[int] = 1
    description: Optional[str] = None


class RecipeMetadata(BaseModel):
    recipe_id: str
    name: str
    version: str = "1.0.0"
    category: str
    group: Optional[str] = None
    subgroup: Optional[str] = None
    # Kind of unstructured file the recipe works on: "image", "audio" or "video".
    # None for ordinary table recipes. The frontend uses it to filter the file picker.
    media_type: Optional[str] = None
    description: str
    input_types: List[str]
    output_types: List[str]
    inputs: List[RecipePort] = []
    outputs: List[RecipePort] = []
    parameters_schema: Dict[str, Any]
    # True = implemented and usable. False = planned / "coming soon": listed so the
    # frontend can show it, but it cannot be run, tested or validated yet.
    enabled: bool = True
    # False = hidden by an administrator in the 'workflow_recipes' table: left out of the recipe list,
    # but workflows that already use it keep running.
    is_active: bool = True
    # Row of connector_types this recipe belongs to (from workflow_recipes); None when not mapped
    connector_id: Optional[int] = None
    # Official recipe icon slug and static asset URL
    icon: Optional[str] = None
    icon_url: Optional[str] = None
    # Where the recipe can sit in a pipeline: "source" (brings data in), "step" (works on data
    # that flows in), "destination" (sends or writes data out), "canvas" (notes / layout only).
    # Some have two, e.g. Google Sheets reads and writes: ["source", "destination"].
    # Set by the registry (recipes/base/roles.py); the AI builder's source picker filters on it.
    roles: List[str] = []

class BaseRecipe(ABC):
    """
    Abstract base class for all Pipeline Recipes.
    Every transformation, ML model, or loader must implement this interface.
    """

    recipe_id: str
    name: str
    version: str = "1.0.0"
    category: str
    media_type: Optional[str] = None  # "image" | "audio" | "video" for media recipes, else None
    description: str
    input_types: List[str]
    output_types: List[str]
    inputs: Optional[List[RecipePort]] = None
    outputs: Optional[List[RecipePort]] = None
    icon: Optional[str] = None
    icon_url: Optional[str] = None

    def get_inputs(self) -> List[RecipePort]:
        """
        Returns structured input port definitions for canvas handle rendering.
        Defaults to generating ports from input_types for backward compatibility.
        """
        if getattr(self, "inputs", None) is not None:
            return self.inputs
        ports: List[RecipePort] = []
        for i, t in enumerate(self.input_types or []):
            p_id = "input" if len(self.input_types) == 1 else f"input_{i+1}"
            label = "Input Table" if t == "dataframe" else f"Input ({t})"
            ports.append(RecipePort(id=p_id, label=label, type=t, required=True, max_connections=1))
        return ports

    def get_outputs(self) -> List[RecipePort]:
        """
        Returns structured output port definitions for canvas handle rendering.
        Defaults to generating ports from output_types for backward compatibility.
        """
        if getattr(self, "outputs", None) is not None:
            return self.outputs
        ports: List[RecipePort] = []
        for i, t in enumerate(self.output_types or []):
            p_id = "output" if len(self.output_types) == 1 else f"output_{i+1}"
            label = "Output Table" if t == "dataframe" else f"Output ({t})"
            ports.append(RecipePort(id=p_id, label=label, type=t, description="Primary output" if t != "dataframe" else "Primary dataset"))
        return ports

    @abstractmethod
    def get_schema(self) -> Dict[str, Any]:
        """
        Returns JSON Schema for the recipe's configuration parameters.
        The frontend will use this schema to render dynamic UI forms.
        """
        pass

    def validate_config(self, config: Dict[str, Any]) -> List[str]:
        """
        Validates provided configuration against requirements.
        Returns a list of error strings if invalid, empty list if valid.
        """
        return []

    @abstractmethod
    def execute(self, inputs: Dict[str, Any], config: Dict[str, Any], context: Optional[Any] = None) -> Dict[str, Any]:
        """
        Executes the recipe logic deterministically.
        :param inputs: Dict of input artifacts (e.g. {"df": DataFrame} or {"model": Model, "test_df": DataFrame})
        :param config: User configuration matching get_schema()
        :param context: Execution context (storage manager, logger, MLflow, etc.)
        :return: Dict of outputs (e.g. {"df": transformed_df} or {"model": trained_model})
        """
        pass

    @classmethod
    def enrich_schema_input_types(cls, schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensures all properties in the schema have an explicit 'input_type' matching
        frontend Inspector widgets and scrubs empty string defaults on column/metric/target fields.
        """
        if not isinstance(schema, dict):
            return schema

        props = schema.get("properties")
        if not isinstance(props, dict):
            return schema

        for prop_name, prop_data in props.items():
            if not isinstance(prop_data, dict):
                continue

            # Recursively enrich nested properties (e.g. array items with object properties)
            if "properties" in prop_data:
                cls.enrich_schema_input_types(prop_data)
            if "items" in prop_data and isinstance(prop_data["items"], dict) and "properties" in prop_data["items"]:
                cls.enrich_schema_input_types(prop_data["items"])

            low_name = prop_name.lower()

            # Rule: Keep parameter schemas free of empty string defaults on keys containing column, metric, or target
            if any(k in low_name for k in ("column", "metric", "target")):
                if prop_data.get("default") == "":
                    prop_data.pop("default", None)

            # If input_type is already set, normalize it if necessary
            current_input_type = prop_data.get("input_type")
            if current_input_type:
                if current_input_type == "select":
                    prop_data["input_type"] = "dropdown"
                continue

            prop_type = prop_data.get("type", "")
            has_enum = "enum" in prop_data

            if has_enum or prop_type in ("select", "radio"):
                if prop_type == "array" or ("items" in prop_data and isinstance(prop_data["items"], dict) and "enum" in prop_data["items"]):
                    prop_data["input_type"] = "multi_select"
                else:
                    prop_data["input_type"] = "dropdown"
            elif prop_type == "boolean":
                prop_data["input_type"] = "checkbox"
            elif prop_type in ("number", "integer", "float"):
                if "minimum" in prop_data and "maximum" in prop_data:
                    prop_data["input_type"] = "slider"
                else:
                    prop_data["input_type"] = "number"
            elif prop_type == "textarea" or any(kw in low_name for kw in ("query", "code", "sql", "formula", "prompt", "script", "template", "message_body")):
                prop_data["input_type"] = "textarea"
            elif prop_type == "object" or any(kw in low_name for kw in ("mapping", "conversions", "dictionary", "key_value")):
                prop_data["input_type"] = "key_value"
            elif prop_type == "password" or any(kw in low_name for kw in ("password", "secret")):
                prop_data["input_type"] = "password"
            elif any(kw in low_name for kw in ("dataset_id", "file_id", "image_files", "input_file")):
                prop_data["input_type"] = "file_select"
            elif prop_type == "array":
                if any(kw in low_name for kw in ("column", "feature", "key", "group", "subset", "order", "drop", "select", "exclude", "include", "target")):
                    prop_data["input_type"] = "multi_column_select"
                else:
                    prop_data["input_type"] = "tags"
            else:
                is_excluded_col = any(low_name.endswith(sfx) for sfx in ("_format", "_name", "_prefix", "_suffix", "_unit", "_type", "_mode", "_action", "_style", "_strategy", "_method", "_provider", "_delim", "_delimiter", "_val", "_value")) or any(k in low_name for k in ("suffix", "prefix", "new_col", "new_name", "output_col", "new_column"))
                if not is_excluded_col and (
                    low_name in ("column", "target", "label", "date_column", "time_column", "timestamp_column", "target_column")
                    or low_name.endswith(("_column", "_col", "_field"))
                    or ("column" in low_name and not any(kw in low_name for kw in ("columns", "order", "mapping", "prefix", "suffix", "count")))
                    or ("target" in low_name and not any(kw in low_name for kw in ("targets", "target_currencies", "metric", "directory", "size", "length", "ratio", "count")))
                ):
                    prop_data["input_type"] = "column_select"
                else:
                    prop_data["input_type"] = "text"

        schema = cls.enrich_credential_management_schema(schema)
        return schema

    @classmethod
    def enrich_credential_management_schema(cls, schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Dynamically enriches schemas for recipes requiring authentication/credentials
        with a 'save_credential' toggle and 'credential_name' input so users can save
        credentials directly from the canvas settings drawer without a separate API.
        """
        if not isinstance(schema, dict):
            return schema

        props = schema.get("properties")
        if not isinstance(props, dict):
            return schema

        # Check if already defined
        if "save_credential" in props:
            return schema

        # Check if this recipe takes credentials or connection parameters
        cred_trigger_keywords = (
            "credential_id", "password", "api_key", "secret_key", "sasl_password",
            "access_token", "auth_token", "account_key", "private_key", "client_secret",
            "app_password", "connection_mode", "bot_token", "api_token"
        )
        has_credentials = any(
            any(kw in k.lower() for kw in cred_trigger_keywords)
            for k in props.keys()
        )

        if not has_credentials:
            return schema

        # Find target section if sections exist
        target_section = None
        sections = schema.get("sections")
        if isinstance(sections, list) and sections:
            section_ids = [s.get("id") for s in sections if isinstance(s, dict)]
            for cand in ("connection", "credentials", "auth", "authentication", "security"):
                if cand in section_ids:
                    target_section = cand
                    break
            if not target_section:
                # Find section of the first credential property
                for k, v in props.items():
                    if isinstance(v, dict) and any(kw in k.lower() for kw in cred_trigger_keywords):
                        target_section = v.get("section")
                        if target_section:
                            break

        save_cred_prop: Dict[str, Any] = {
            "type": "boolean",
            "title": "Save Credential for Future Use",
            "input_type": "toggle",
            "default": False,
            "description": "Securely encrypt and save these credentials in your workspace vault for reuse across other pipelines."
        }
        if target_section:
            save_cred_prop["section"] = target_section
        if "connection_mode" in props:
            save_cred_prop["visible_when"] = {
                "field": "connection_mode",
                "not_equals": "credential"
            }
        elif "auth_mode" in props:
            save_cred_prop["visible_when"] = {
                "field": "auth_mode",
                "not_equals": "none"
            }

        cred_name_prop: Dict[str, Any] = {
            "type": "string",
            "title": "Saved Credential Name",
            "input_type": "text",
            "placeholder": "e.g. My Saved Credential",
            "description": "Friendly name to identify this stored credential in the platform vault.",
            "visible_when": {
                "field": "save_credential",
                "equals": True
            }
        }
        if target_section:
            cred_name_prop["section"] = target_section

        # Position credential_id, save_credential, and credential_name ABOVE at the very top (or right after connection_mode)
        existing_cred_id_prop = props.get("credential_id")
        cred_id_prop = existing_cred_id_prop or {
            "type": "string",
            "title": "Select Saved Credential",
            "input_type": "credential_dropdown",
            "description": "Select a previously stored credential from your workspace vault, or enter details below."
        }
        if target_section and "section" not in cred_id_prop:
            cred_id_prop["section"] = target_section

        new_props: Dict[str, Any] = {}

        # 1. If connection_mode is in props, place connection_mode first
        if "connection_mode" in props:
            new_props["connection_mode"] = props["connection_mode"]

        # 2. Place credential_id, save_credential, and credential_name right above
        new_props["credential_id"] = cred_id_prop
        new_props["save_credential"] = save_cred_prop
        new_props["credential_name"] = cred_name_prop

        # 3. Add all remaining properties in their original relative order
        for k, v in props.items():
            if k not in new_props:
                new_props[k] = v

        schema["properties"] = new_props
        return schema

    @staticmethod
    def add_description_field(schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Every recipe gets a 'Description' setting (single-line text) for notes about what the
        step does. Recipes that already define their own 'description' setting keep it.
        The value is only stored with the node; no recipe uses it when the step runs.
        """
        if not isinstance(schema, dict):
            return schema
        props = schema.get("properties")
        if not isinstance(props, dict) or "description" in props:
            return schema
        field: Dict[str, Any] = {
            "type": "string",
            "title": "Description",
            "input_type": "text",
            "default": "",
            "description": "Notes about what this step does. Not used when the step runs.",
        }
        sections = schema.get("sections")
        if isinstance(sections, list) and sections and isinstance(sections[-1], dict) and sections[-1].get("id"):
            field["section"] = sections[-1]["id"]          # last field of the last section
        return {**schema, "properties": {**props, "description": field}}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "get_schema" in cls.__dict__:
            orig_get_schema = cls.__dict__["get_schema"]
            def wrapped_get_schema(self, *args, **kw):
                raw_schema = orig_get_schema(self, *args, **kw)
                return BaseRecipe.add_description_field(BaseRecipe.enrich_schema_input_types(raw_schema))
            # Preserve original docstring and function metadata
            wrapped_get_schema.__name__ = orig_get_schema.__name__
            wrapped_get_schema.__doc__ = orig_get_schema.__doc__
            cls.get_schema = wrapped_get_schema

    def to_code(self, config: Dict[str, Any]) -> str:
        """
        Renders the recipe configuration as a clean Python code snippet for the Node Code-View (Section 9).
        """
        args_str = ", ".join(f"{k}={repr(v)}" for k, v in config.items())
        return f"# Recipe: {self.name}\n# ID: {self.recipe_id}\nresult = {self.recipe_id}({args_str})"

    def to_metadata(self) -> RecipeMetadata:
        schema = self.get_schema()
        schema = self.add_description_field(self.enrich_schema_input_types(schema))
        from backend.app.recipes.base.icons import resolve_recipe_icon
        icon_slug, icon_url = resolve_recipe_icon(
            recipe_id=self.recipe_id,
            category=self.category,
            existing_icon=getattr(self, "icon", None),
            existing_icon_url=getattr(self, "icon_url", None),
        )
        return RecipeMetadata(
            recipe_id=self.recipe_id,
            name=self.name,
            version=self.version,
            category=self.category,
            group=getattr(self, "group", None),
            subgroup=getattr(self, "subgroup", None),
            media_type=self.media_type,
            description=self.description,
            input_types=self.input_types,
            output_types=self.output_types,
            inputs=self.get_inputs(),
            outputs=self.get_outputs(),
            parameters_schema=schema,
            icon=icon_slug,
            icon_url=icon_url,
        )

    def inspect(
        self,
        action: str,
        config: Dict[str, Any],
        context: Optional[Any] = None,
        schema_name: Optional[str] = None,
        table_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Introspects external resources (databases, tables, columns, APIs).
        Override in connector recipes to provide live and simulated metadata exploration.
        """
        return {
            "success": False,
            "error": f"Recipe '{self.recipe_id}' does not support live introspection.",
            "message": f"Recipe '{self.recipe_id}' does not support live introspection.",
        }
