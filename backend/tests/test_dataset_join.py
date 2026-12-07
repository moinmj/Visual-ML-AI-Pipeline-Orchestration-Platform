import pytest
import pandas as pd
import numpy as np
from backend.app.recipes.base.registry import recipe_registry
from backend.app.recipes.preprocessing.dataset_join import DatasetJoinRecipe
from backend.app.engine.dag.graph import WorkflowGraph, WorkflowNode, WorkflowEdge
from backend.app.engine.execution.executor import DAGExecutor
from backend.app.templates.router import get_template


def test_dataset_join_recipe_direct_inner():
    recipe = DatasetJoinRecipe()
    
    # Left: Customers
    df_customers = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "name": ["Alice", "Bob", "Charlie", "David"],
        "city": ["New York", "London", "Paris", "Tokyo"]
    })
    
    # Right: Orders
    df_orders = pd.DataFrame({
        "customer_id": [2, 3, 4, 5],
        "order_id": [101, 102, 103, 104],
        "amount": [250.0, 450.0, 150.0, 800.0]
    })
    
    inputs = {
        "left_dataframe": df_customers,
        "right_dataframe": df_orders
    }
    config = {
        "join_type": "inner",
        "on": "customer_id"
    }
    
    res = recipe.execute(inputs=inputs, config=config)
    assert "dataframe" in res
    merged = res["dataframe"]
    
    # Inner join on customer_id: keys [2, 3, 4] should match -> 3 rows
    assert len(merged) == 3
    assert set(merged["customer_id"]) == {2, 3, 4}
    assert "city" in merged.columns
    assert "amount" in merged.columns
    
    metrics = res["metrics"]
    assert metrics["join_type"] == "INNER"
    assert metrics["left_rows"] == 4
    assert metrics["right_rows"] == 4
    assert metrics["merged_rows"] == 3
    assert metrics["left_match_rate_pct"] == 75.0
    assert metrics["right_match_rate_pct"] == 75.0


def test_dataset_join_recipe_left_and_outer_with_differing_keys():
    recipe = DatasetJoinRecipe()
    
    # Left uses 'cust_id'
    df_left = pd.DataFrame({
        "cust_id": [10, 20, 30],
        "tier": ["Gold", "Silver", "Bronze"],
        "score": [90, 80, 70]
    })
    
    # Right uses 'user_id'
    df_right = pd.DataFrame({
        "user_id": [20, 30, 40],
        "balance": [5000, 3000, 1000],
        "score": [85, 75, 65]  # Overlapping column
    })
    
    inputs = {
        "left_dataframe": df_left,
        "right_dataframe": df_right
    }
    
    # Left Join
    config_left = {
        "join_type": "left",
        "left_on": "cust_id",
        "right_on": "user_id",
        "suffixes": ["_left", "_right"]
    }
    res_left = recipe.execute(inputs=inputs, config=config_left)
    merged_left = res_left["dataframe"]
    assert len(merged_left) == 3
    assert "score_left" in merged_left.columns
    assert "score_right" in merged_left.columns
    assert merged_left[merged_left["cust_id"] == 10]["balance"].isna().values[0]

    # Outer Join
    config_outer = {
        "join_type": "outer",
        "left_on": "cust_id",
        "right_on": "user_id"
    }
    res_outer = recipe.execute(inputs=inputs, config=config_outer)
    merged_outer = res_outer["dataframe"]
    # Outer join keys: [10, 20, 30, 40] -> 4 rows
    assert len(merged_outer) == 4


def test_dataset_join_missing_key_validation():
    recipe = DatasetJoinRecipe()
    
    df_a = pd.DataFrame({"id": [1, 2]})
    df_b = pd.DataFrame({"other_id": [1, 2]})
    
    # 1. Config validation fails if neither on nor left_on/right_on
    errs = recipe.validate_config({"join_type": "inner"})
    assert len(errs) > 0

    # 2. Execution fails with clear KeyError when on key does not exist
    with pytest.raises(KeyError) as exc_info:
        recipe.execute(
            inputs={"left_dataframe": df_a, "right_dataframe": df_b},
            config={"join_type": "inner", "on": "non_existent_key"}
        )
    assert "Join key 'non_existent_key' was not found" in str(exc_info.value)


def test_dataset_join_in_workflow_dag_end_to_end():
    # Construct complete DAG: 2 Loaders -> Join -> Split -> Trainer -> Evaluator
    df_users = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "age": [25, 32, 45, 29, 50, 22, 38, 41, 55, 30],
        "churn": [0, 1, 0, 1, 0, 0, 1, 0, 1, 0]
    })
    
    df_usage = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "monthly_calls": [120, 20, 300, 15, 450, 90, 35, 210, 10, 180],
        "data_gb": [10.5, 1.2, 25.0, 0.5, 40.0, 8.0, 2.0, 15.0, 0.8, 12.0]
    })
    
    workflow = WorkflowGraph(
        nodes=[
            WorkflowNode(
                id="n_users",
                recipe_id="csv_loader",
                config={"dataframe": df_users}
            ),
            WorkflowNode(
                id="n_usage",
                recipe_id="csv_loader",
                config={"dataframe": df_usage}
            ),
            WorkflowNode(
                id="n_join",
                recipe_id="dataset_join",
                config={"join_type": "inner", "on": "user_id"}
            ),
            WorkflowNode(
                id="n_split",
                recipe_id="train_test_split",
                config={"target_column": "churn", "test_size": 0.3, "random_state": 42}
            ),
            WorkflowNode(
                id="n_rf",
                recipe_id="random_forest_trainer",
                config={"target_column": "churn", "n_estimators": 10, "max_depth": 4}
            ),
            WorkflowNode(
                id="n_eval",
                recipe_id="model_evaluator",
                config={}
            )
        ],
        edges=[
            WorkflowEdge(source="n_users", target="n_join", target_handle="left"),
            WorkflowEdge(source="n_usage", target="n_join", target_handle="right"),
            WorkflowEdge(source="n_join", target="n_split"),
            WorkflowEdge(source="n_split", target="n_rf"),
            WorkflowEdge(source="n_split", target="n_eval"),
            WorkflowEdge(source="n_rf", target="n_eval")
        ]
    )
    
    res = DAGExecutor.execute_workflow(
        execution_id="exec_test_join_dag",
        workflow=workflow
    )
    
    assert res.status == "SUCCESS"
    assert res.final_metrics is not None
    assert "accuracy" in res.final_metrics or "roc_auc" in res.final_metrics or "f1_score" in res.final_metrics
    
    # Check that join node executed and reported join metrics
    join_node_res = next(r for r in res.node_results if r.node_id == "n_join")
    assert join_node_res.status == "SUCCESS"


def test_dataset_join_graph_validation_diagnostics():
    # Only 1 parent connected to dataset_join
    workflow = WorkflowGraph(
        nodes=[
            WorkflowNode(id="n_csv", recipe_id="csv_loader", config={"dataset_id": "test_ds"}),
            WorkflowNode(id="n_join", recipe_id="dataset_join", config={"join_type": "inner", "on": "id"})
        ],
        edges=[
            WorkflowEdge(source="n_csv", target="n_join")
        ]
    )
    
    diagnostics = workflow.get_diagnostics()
    # Should flag incomplete connections warning
    assert any("Incomplete Connections" in w["message"] for w in diagnostics["warnings"])


@pytest.mark.asyncio
async def test_template_multi_dataset_join():
    tpl = await get_template("multi_dataset_join")
    assert tpl["id"] == "multi_dataset_join"
    assert tpl["node_count"] == 6
    assert any(n["recipe_id"] == "dataset_join" for n in tpl["dag"]["nodes"])


@pytest.mark.asyncio
async def test_autowire_with_dataset_join():
    from backend.app.recommendation.router import autowire_nodes, AutoWireRequest

    req = AutoWireRequest(
        nodes=[
            {"id": "node_loader_a", "recipe_id": "csv_loader", "label": "Customers", "position": {"x": 40, "y": 50}},
            {"id": "node_loader_b", "recipe_id": "csv_loader", "label": "Transactions", "position": {"x": 40, "y": 200}},
            {"id": "node_join", "recipe_id": "dataset_join", "label": "Join Customers and Transactions", "position": {"x": 300, "y": 120}},
            {"id": "node_split", "recipe_id": "train_test_split", "label": "Splitter", "position": {"x": 550, "y": 120}},
            {"id": "node_model", "recipe_id": "xgboost_trainer", "label": "XGBoost", "position": {"x": 800, "y": 120}},
            {"id": "node_eval", "recipe_id": "model_evaluator", "label": "Evaluator", "position": {"x": 1050, "y": 120}},
        ]
    )

    res = await autowire_nodes(req)
    assert res["status"] == "AUTOWIRED"
    edges = res["edges"]

    # Verify both loader_a and loader_b connect to node_join with handles
    edge_a = next((e for e in edges if e["source"] == "node_loader_a" and e["target"] == "node_join"), None)
    assert edge_a is not None
    assert edge_a["target_handle"] == "left"

    edge_b = next((e for e in edges if e["source"] == "node_loader_b" and e["target"] == "node_join"), None)
    assert edge_b is not None
    assert edge_b["target_handle"] == "right"

    # Verify loaders do NOT connect to each other!
    assert not any(e["source"] == "node_loader_a" and e["target"] == "node_loader_b" for e in edges)
    assert not any(e["source"] == "node_loader_b" and e["target"] == "node_loader_a" for e in edges)

    # Verify join connects downstream to splitter
    assert any(e["source"] == "node_join" and e["target"] == "node_split" for e in edges)

    # Verify splitter connects to model and evaluator
    assert any(e["source"] == "node_split" and e["target"] == "node_model" for e in edges)
    assert any(e["source"] == "node_split" and e["target"] == "node_eval" for e in edges)


def test_dataset_join_databricks_conditions_selection_and_renaming():
    recipe = DatasetJoinRecipe()

    df_sales = pd.DataFrame({
        "Store": [1, 1, 2, 3],
        "Date": ["2012-01-01", "2012-01-08", "2012-01-01", "2012-01-01"],
        "Weekly_Sales": [24000, 26000, 15000, 18000],
        "Temperature": [45.0, 47.0, 50.0, 52.0],
        "Fuel_Price": [3.5, 3.6, 3.5, 3.7]
    })

    df_weather = pd.DataFrame({
        "Store_ID": [1, 1, 2, 4],
        "Date_Val": ["2012-01-01", "2012-01-08", "2012-01-01", "2012-01-01"],
        "CPI": [211.0, 211.5, 190.0, 220.0],
        "Unemployment": [8.1, 8.0, 7.5, 6.9],
        "Extra_Col_To_Drop": [1, 2, 3, 4]
    })

    config = {
        "join_type": "inner",
        # 1. Composite Databricks conditions: Store = Store_ID AND Date = Date_Val
        "conditions": [
            {"left": "Store", "right": "Store_ID"},
            {"left": "Date", "right": "Date_Val"}
        ],
        # 2. Databricks Column Selection: Keep only Weekly_Sales from left, and CPI + Unemployment from right
        "selected_columns_left": ["Weekly_Sales"],
        "selected_columns_right": ["CPI", "Unemployment"],
        # 3. Databricks Inline Renaming
        "rename_columns_left": {"Weekly_Sales": "target_sales"},
        "rename_columns_right": {"CPI": "consumer_price_index"}
    }

    res = recipe.execute(
        inputs={"left_dataframe": df_sales, "right_dataframe": df_weather},
        config=config
    )

    df_res = res["dataframe"]
    # Verify Store 1 (2 dates) + Store 2 (1 date) = 3 rows matched
    assert len(df_res) == 3
    # Check that selected and renamed columns are present
    assert "target_sales" in df_res.columns
    assert "consumer_price_index" in df_res.columns
    assert "Unemployment" in df_res.columns
    # Check that unselected columns were omitted (e.g. Fuel_Price, Temperature, Extra_Col_To_Drop)
    assert "Fuel_Price" not in df_res.columns
    assert "Temperature" not in df_res.columns
    assert "Extra_Col_To_Drop" not in df_res.columns


def test_dataset_join_split_join_outputs():
    recipe = DatasetJoinRecipe()

    df_left = pd.DataFrame({"id": [1, 2, 3], "val_a": ["A1", "A2", "A3"]})
    df_right = pd.DataFrame({"id": [2, 3, 4], "val_b": ["B2", "B3", "B4"]})

    config = {
        "join_type": "split",
        "on": "id"
    }

    res = recipe.execute(
        inputs={"left_dataframe": df_left, "right_dataframe": df_right},
        config=config
    )

    assert "matched_dataframe" in res
    assert "left_unmatched_dataframe" in res
    assert "right_unmatched_dataframe" in res

    # Matched rows: id=2, 3 (2 rows)
    assert len(res["matched_dataframe"]) == 2
    # Left unmatched: id=1 (1 row)
    assert len(res["left_unmatched_dataframe"]) == 1
    assert res["left_unmatched_dataframe"]["id"].values[0] == 1
    # Right unmatched: id=4 (1 row)
    assert len(res["right_unmatched_dataframe"]) == 1
    assert res["right_unmatched_dataframe"]["id"].values[0] == 4

    metrics = res["metrics"]
    assert metrics["matched_rows"] == 2
    assert metrics["left_unmatched_rows"] == 1
    assert metrics["right_unmatched_rows"] == 1


@pytest.mark.asyncio
async def test_workflow_multi_dataset_endpoints():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app
    from backend.app.infrastructure.database.session import init_db
    from backend.app.core.security import get_current_user, TokenData
    import uuid

    from backend.app.core.tenant_context import set_current_tenant_id, set_current_user_id

    def mock_user():
        set_current_tenant_id(1)
        set_current_user_id("test")
        return TokenData("test", 1, ["Tenant Admin", "Data Scientist", "ML Engineer"], ["*"])

    app.dependency_overrides[get_current_user] = mock_user
    set_current_tenant_id(1)
    set_current_user_id("test")

    def auth_headers():
        return {"Authorization": "Bearer mock-token"}

    try:
        await init_db()
    except Exception as e:
        pytest.skip(f"Test database not available: {e}")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", headers=auth_headers()) as client:
        # 1. Upload two datasets: Customers.csv and Orders.csv
        csv_customers = b"customer_id,name,age\n1,Alice,25\n2,Bob,30\n"
        up_c = await client.post(
            "/api/v1/datasets/upload",
            files={"file": ("Customers.csv", csv_customers, "text/csv")},
            data={"name": "Customers.csv"}
        )
        assert up_c.status_code == 201
        cust_id = up_c.json()["id"]

        csv_orders = b"customer_id,order_id,amount\n1,101,50.0\n2,102,120.0\n"
        up_o = await client.post(
            "/api/v1/datasets/upload",
            files={"file": ("Orders.csv", csv_orders, "text/csv")},
            data={"name": "Orders.csv"}
        )
        assert up_o.status_code == 201
        ord_id = up_o.json()["id"]

        # 2. Create a join workflow
        wf_id = str(uuid.uuid4())
        payload = {
            "workflow_id": wf_id,
            "name": "Customer Churn Prediction",
            "dataset_id": cust_id,
            "dataset_name": "Customers.csv",
            "nodes": [
                {"id": "node_left", "recipe_id": "csv_loader", "config": {"dataset_id": cust_id, "dataset_name": "Customers.csv"}},
                {"id": "node_right", "recipe_id": "csv_loader", "config": {"dataset_id": ord_id, "dataset_name": "Orders.csv"}},
                {"id": "node_join", "recipe_id": "dataset_join", "config": {"join_type": "inner", "on": "customer_id"}}
            ],
            "edges": [
                {"source": "node_left", "target": "node_join", "target_handle": "left"},
                {"source": "node_right", "target": "node_join", "target_handle": "right"}
            ],
            "node_configs": {
                "node_left": {"recipe_id": "csv_loader", "config": {"dataset_id": cust_id, "dataset_name": "Customers.csv"}},
                "node_right": {"recipe_id": "csv_loader", "config": {"dataset_id": ord_id, "dataset_name": "Orders.csv"}},
                "node_join": {"recipe_id": "dataset_join", "config": {"join_type": "inner", "on": "customer_id"}}
            }
        }

        # 3. Test POST /api/v1/workflows/
        save_resp = await client.post("/api/v1/workflows/", json=payload)
        assert save_resp.status_code == 201
        data = save_resp.json()
        assert data["workflow_id"] == wf_id
        assert data["id"] == wf_id
        assert data["name"] == "Customer Churn Prediction"
        assert data["dataset_id"] == cust_id
        assert data["dataset_name"] == "Customers.csv"
        assert len(data["datasets"]) == 2

        ds_left = next(d for d in data["datasets"] if d["id"] == cust_id)
        assert ds_left["name"] == "Customers.csv"
        assert ds_left["role"] == "Primary (Left)"

        ds_right = next(d for d in data["datasets"] if d["id"] == ord_id)
        assert ds_right["name"] == "Orders.csv"
        assert ds_right["role"] == "Secondary (Right)"

        # 4. Test GET /api/v1/workflows/{id}
        get_resp = await client.get(f"/api/v1/workflows/{wf_id}")
        assert get_resp.status_code == 200
        get_data = get_resp.json()
        assert get_data["workflow_id"] == wf_id
        assert len(get_data["datasets"]) == 2
        assert get_data["datasets"][0]["role"] == "Primary (Left)"
        assert get_data["datasets"][1]["role"] == "Secondary (Right)"

        # 5. Test GET /api/v1/workflows/ (list)
        list_resp = await client.get("/api/v1/workflows/?search=Customer+Churn")
        assert list_resp.status_code == 200
        list_data = list_resp.json()
        matching = [w for w in list_data["data"] if w["id"] == wf_id]
        assert len(matching) == 1
        item = matching[0]
        assert item["workflow_id"] == wf_id
        assert len(item["datasets"]) == 2
        assert item["datasets"][0]["role"] == "Primary (Left)"
        assert item["datasets"][1]["role"] == "Secondary (Right)"

        # 6. Execute workflow to generate node output table
        exec_resp = await client.post(f"/api/v1/workflows/{wf_id}/execute")
        assert exec_resp.status_code == 200
        exec_data = exec_resp.json()
        exec_id = exec_data["execution_id"]

        # 7. Test GET /{execution_id}/nodes/{node_id}/data (Paginated Table Grid for UI)
        grid_resp = await client.get(f"/api/v1/workflows/{exec_id}/nodes/node_join/data?page=1&limit=10")
        assert grid_resp.status_code == 200
        grid_data = grid_resp.json()
        assert grid_data["execution_id"] == exec_id
        assert grid_data["node_id"] == "node_join"
        assert grid_data["total_rows"] == 2
        assert "_merge" not in grid_data["columns"]
        assert "customer_id" in grid_data["columns"]
        assert "amount" in grid_data["columns"]
        assert len(grid_data["data"]) == 2

        # 8. Test GET /{execution_id}/nodes/{node_id}/export-csv (Direct CSV File Download)
        csv_resp = await client.get(f"/api/v1/workflows/{exec_id}/nodes/node_join/export-csv")
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        assert "attachment" in csv_resp.headers["content-disposition"]
        csv_text = csv_resp.text
        assert "customer_id" in csv_text
        assert "Alice" in csv_text
        assert "_merge" not in csv_text

        # 9. Test POST /export-dataset (Save to Datasets Library)
        export_resp = await client.post("/api/v1/workflows/export-dataset", json={
            "execution_id": exec_id,
            "node_id": "node_join",
            "dataset_name": "Exported_Joined_Table"
        })
        assert export_resp.status_code == 201
        exp_res = export_resp.json()
        assert exp_res["status"] == "SUCCESS"
        assert exp_res["dataset"]["name"] == "Exported_Joined_Table"
        assert exp_res["dataset"]["row_count"] == 2


def test_dataset_join_recipe_metadata_and_structured_ports():
    recipe = DatasetJoinRecipe()
    meta = recipe.to_metadata()
    assert meta.recipe_id == "dataset_join"

    # 1. Inputs port definitions
    input_port_ids = [p.id for p in meta.inputs]
    assert "left" in input_port_ids
    assert "right" in input_port_ids
    left_port = next(p for p in meta.inputs if p.id == "left")
    assert left_port.label == "Left Table (Primary)"
    assert left_port.type == "dataframe"
    assert left_port.required is True
    assert left_port.max_connections == 1

    # 2. Outputs port definitions
    output_port_ids = [p.id for p in meta.outputs]
    assert "joined" in output_port_ids
    assert "unmatched_left" in output_port_ids
    assert "unmatched_right" in output_port_ids

    # 3. Parameters schema does NOT leak topology (no left_parent_id / right_parent_id)
    props = meta.parameters_schema.get("properties", {})
    assert "left_parent_id" not in props
    assert "right_parent_id" not in props
    assert "conditions" in props
    assert props["conditions"]["type"] == "array"


def test_dataset_join_standardized_conditions_execution():
    recipe = DatasetJoinRecipe()
    df_left = pd.DataFrame({
        "order_id": [101, 102, 103],
        "cust_id": ["C1", "C2", "C3"],
        "amount": [100.0, 200.0, 300.0]
    })
    df_right = pd.DataFrame({
        "customer_id": ["C1", "C2", "C4"],
        "name": ["Alice", "Bob", "Dan"]
    })
    inputs = {
        "left_dataframe": df_left,
        "right_dataframe": df_right
    }
    config = {
        "join_type": "inner",
        "conditions": [
            {"left": "cust_id", "right": "customer_id", "operator": "="}
        ]
    }
    res = recipe.execute(inputs=inputs, config=config)
    df_out = res["dataframe"]
    assert len(df_out) == 2
    assert set(df_out["cust_id"]) == {"C1", "C2"}
    assert "amount" in df_out.columns
    assert "name" in df_out.columns


@pytest.mark.asyncio
async def test_workflow_schema_inference_endpoint():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app
    from backend.app.infrastructure.database.session import init_db
    from backend.app.core.security import get_current_user, TokenData
    from backend.app.datasets.models import Dataset
    from backend.app.infrastructure.database.session import AsyncSessionLocal
    import uuid

    from backend.app.core.tenant_context import set_current_tenant_id, set_current_user_id

    def mock_user():
        set_current_tenant_id(1)
        set_current_user_id("test")
        return TokenData("test", 1, ["Tenant Admin", "Data Scientist", "ML Engineer"], ["*"])

    app.dependency_overrides[get_current_user] = mock_user
    set_current_tenant_id(1)
    set_current_user_id("test")

    def auth_headers():
        return {"Authorization": "Bearer mock-token"}

    try:
        await init_db()
    except Exception as e:
        pytest.skip(f"Test database not available: {e}")

    ds_orders_id = f"ds_orders_{uuid.uuid4().hex[:8]}"
    ds_customers_id = f"ds_customers_{uuid.uuid4().hex[:8]}"

    async with AsyncSessionLocal() as session:
        ds_orders = Dataset(
            id=ds_orders_id,
            tenant_id=1,
            name="Orders Dataset",
            file_name="orders.csv",
            file_format="csv",
            file_size_bytes=1024,
            storage_path="mock/orders.csv",
            row_count=100,
            column_count=3,
            profile={
                "columns": {
                    "order_id": {"name": "order_id", "inferred_type": "numeric"},
                    "cust_id": {"name": "cust_id", "inferred_type": "string"},
                    "amount": {"name": "amount", "inferred_type": "numeric"}
                }
            }
        )
        ds_customers = Dataset(
            id=ds_customers_id,
            tenant_id=1,
            name="Customers Dataset",
            file_name="customers.csv",
            file_format="csv",
            file_size_bytes=1024,
            storage_path="mock/customers.csv",
            row_count=50,
            column_count=3,
            profile={
                "columns": {
                    "customer_id": {"name": "customer_id", "inferred_type": "string"},
                    "name": {"name": "name", "inferred_type": "string"},
                    "city": {"name": "city", "inferred_type": "string"}
                }
            }
        )
        session.add_all([ds_orders, ds_customers])
        await session.commit()

    infer_payload = {
        "nodes": [
            {"id": "node_orders", "recipe_id": "csv_loader", "config": {"dataset_id": ds_orders_id}},
            {"id": "node_customers", "recipe_id": "csv_loader", "config": {"dataset_id": ds_customers_id}},
            {
                "id": "node_join",
                "recipe_id": "dataset_join",
                "config": {
                    "join_type": "inner",
                    "conditions": [{"left": "cust_id", "right": "customer_id", "operator": "="}]
                }
            }
        ],
        "edges": [
            {"source": "node_orders", "target": "node_join", "source_handle": "output", "target_handle": "left"},
            {"source": "node_customers", "target": "node_join", "source_handle": "output", "target_handle": "right"}
        ]
    }

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", headers=auth_headers()) as client:
        resp = await client.post("/api/v1/workflows/infer-schema", json=infer_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        schemas = data["node_schemas"]

        assert "node_orders" in schemas
        assert schemas["node_orders"]["columns"] == ["order_id", "cust_id", "amount"]

        assert "node_customers" in schemas
        assert schemas["node_customers"]["columns"] == ["customer_id", "name", "city"]

        assert "node_join" in schemas
        join_schema = schemas["node_join"]
        assert join_schema["available_left_columns"] == ["order_id", "cust_id", "amount"]
        assert join_schema["available_right_columns"] == ["customer_id", "name", "city"]
        assert "order_id" in join_schema["columns"]
        assert "name" in join_schema["columns"]
        assert "city" in join_schema["columns"]

        # Verify per-port definitions
        ports = join_schema["ports"]
        assert "joined" in ports
        assert "unmatched_left" in ports
        assert "unmatched_right" in ports
        assert ports["unmatched_left"]["columns"] == ["order_id", "cust_id", "amount"]
        assert ports["unmatched_right"]["columns"] == ["customer_id", "name", "city"]


def test_dag_executor_source_handle_routing_split_join():
    df_customers = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "name": ["Alice", "Bob", "Charlie", "David"]
    })
    df_orders = pd.DataFrame({
        "customer_id": [2, 3],
        "amount": [200.0, 300.0]
    })

    node_left = WorkflowNode(id="loader_left", recipe_id="csv_loader", config={"dataframe": df_customers})
    node_right = WorkflowNode(id="loader_right", recipe_id="csv_loader", config={"dataframe": df_orders})
    node_join = WorkflowNode(id="join_node", recipe_id="dataset_join", config={
        "join_type": "split",
        "on": "customer_id"
    })
    node_unmatched = WorkflowNode(id="filter_unmatched", recipe_id="column_selector", config={"mode": "keep", "columns": ["customer_id", "name"]})

    edge1 = WorkflowEdge(source="loader_left", target="join_node", source_handle="output", target_handle="left")
    edge2 = WorkflowEdge(source="loader_right", target="join_node", source_handle="output", target_handle="right")
    edge_split = WorkflowEdge(source="join_node", target="filter_unmatched", source_handle="unmatched_left", target_handle="input")

    graph = WorkflowGraph(
        nodes=[node_left, node_right, node_join, node_unmatched],
        edges=[edge1, edge2, edge_split]
    )

    res = DAGExecutor.execute_workflow(
        execution_id="test_split_exec",
        workflow=graph
    )
    assert res.status == "SUCCESS"

    node_results = {nr.node_id: nr for nr in res.node_results}
    assert node_results["filter_unmatched"].status == "SUCCESS"
    assert node_results["filter_unmatched"].output_summary["dataframe"]["shape"][0] == 2


def test_dataset_join_recipe_cross_join():
    recipe = DatasetJoinRecipe()
    df_left = pd.DataFrame({"color": ["Red", "Blue"]})
    df_right = pd.DataFrame({"size": ["S", "M", "L"]})

    inputs = {"left_dataframe": df_left, "right_dataframe": df_right}
    config = {"join_type": "cross"}
    res = recipe.execute(inputs=inputs, config=config)

    assert "dataframe" in res
    df_out = res["dataframe"]
    # 2 colors * 3 sizes = 6 rows
    assert len(df_out) == 6
    assert list(df_out.columns) == ["color", "size"]
    assert res["metrics"]["join_type"] == "CROSS"
    assert res["metrics"]["merged_rows"] == 6


def test_dataset_join_recipe_flexible_rename_formats():
    recipe = DatasetJoinRecipe()
    df_left = pd.DataFrame({"cust_id": [1, 2], "city_name": ["NY", "LA"]})
    df_right = pd.DataFrame({"user_id": [1, 2], "rev_amt": [100.0, 200.0]})

    inputs = {"left_dataframe": df_left, "right_dataframe": df_right}

    # Test JSON string and list of dicts renaming
    config = {
        "join_type": "inner",
        "conditions": [{"left": "cust_id", "right": "user_id"}],
        "rename_columns_left": '{"city_name": "location"}',
        "rename_columns_right": [{"column": "rev_amt", "new_name": "revenue"}]
    }

    res = recipe.execute(inputs=inputs, config=config)
    df_out = res["dataframe"]

    assert "location" in df_out.columns
    assert "revenue" in df_out.columns
    assert "city_name" not in df_out.columns
    assert "rev_amt" not in df_out.columns
    assert len(df_out) == 2


def test_workflow_graph_node_configs_and_nested_data():
    # Verify that WorkflowGraph extracts node_configs and nested data.config for validation
    raw_payload = {
        "nodes": [
            {"id": "node_left", "recipe_id": "csv_loader", "position": {"x": 0, "y": 0}},
            {"id": "node_right", "recipe_id": "csv_loader", "position": {"x": 0, "y": 100}},
            {
                "id": "node_join",
                "type": "processor",
                "data": {"recipe_id": "dataset_join", "label": "Joiner"}
            }
        ],
        "edges": [
            {"source": "node_left", "target": "node_join", "target_handle": "left"},
            {"source": "node_right", "target": "node_join", "target_handle": "right"}
        ],
        "node_configs": {
            "node_left": {"delimiter": ","},
            "node_right": {"delimiter": ","},
            "node_join": {
                "join_type": "inner",
                "conditions": [{"left": "id", "right": "id"}]
            }
        }
    }

    graph = WorkflowGraph(**raw_payload)
    join_node = next(n for n in graph.nodes if n.id == "node_join")
    assert join_node.recipe_id == "dataset_join"
    assert join_node.config.get("join_type") == "inner"
    assert join_node.config.get("conditions") == [{"left": "id", "right": "id"}]

    diag = graph.get_diagnostics()
    assert diag["is_valid"] is True
    assert len(diag["errors"]) == 0


def test_dataset_join_non_equi_conditions():
    recipe = DatasetJoinRecipe()
    df_users = pd.DataFrame({
        "user_id": [1, 2, 3],
        "tier": [10, 20, 30]
    })
    df_offers = pd.DataFrame({
        "offer_id": [101, 102, 103],
        "min_tier": [15, 25, 35]
    })

    # Join condition: users whose tier >= offers.min_tier
    # user 1 (tier 10) -> no offers
    # user 2 (tier 20) -> offer 101 (min 15)
    # user 3 (tier 30) -> offer 101 (min 15) and 102 (min 25)
    inputs = {"left_dataframe": df_users, "right_dataframe": df_offers}
    config = {
        "join_type": "inner",
        "conditions": [{"left": "tier", "operator": ">=", "right": "min_tier"}]
    }
    res = recipe.execute(inputs=inputs, config=config)
    df_out = res["dataframe"]
    assert len(df_out) == 3
    # user 2 matched offer 101
    assert set(df_out[df_out["user_id"] == 2]["offer_id"]) == {101}
    # user 3 matched offers 101, 102
    assert set(df_out[df_out["user_id"] == 3]["offer_id"]) == {101, 102}


def test_dataset_join_preserve_merge_indicator():
    recipe = DatasetJoinRecipe()
    df_a = pd.DataFrame({"id": [1, 2], "val_a": ["A1", "A2"]})
    df_b = pd.DataFrame({"id": [2, 3], "val_b": ["B2", "B3"]})

    inputs = {"left_dataframe": df_a, "right_dataframe": df_b}
    config = {
        "join_type": "outer",
        "on": "id",
        "indicator": True
    }
    res = recipe.execute(inputs=inputs, config=config)
    df_out = res["dataframe"]
    assert "_merge" in df_out.columns
    # Check values of _merge
    row_1 = df_out[df_out["id"] == 1].iloc[0]
    assert row_1["_merge"] == "left_only"
    row_2 = df_out[df_out["id"] == 2].iloc[0]
    assert row_2["_merge"] == "both"
    row_3 = df_out[df_out["id"] == 3].iloc[0]
    assert row_3["_merge"] == "right_only"


def test_dataset_join_prefix_options():
    recipe = DatasetJoinRecipe()
    df_a = pd.DataFrame({"id": [1, 2], "name": ["Alpha", "Beta"]})
    df_b = pd.DataFrame({"id": [1, 2], "name": ["Gamma", "Delta"]})

    inputs = {"left_dataframe": df_a, "right_dataframe": df_b}
    config = {
        "join_type": "inner",
        "on": "id",
        "left_prefix": "left_",
        "right_prefix": "right_"
    }
    res = recipe.execute(inputs=inputs, config=config)
    df_out = res["dataframe"]
    assert "left_name" in df_out.columns
    assert "right_name" in df_out.columns
    assert "left_id" in df_out.columns or "id" in df_out.columns


def test_dataset_join_anti_joins_with_conditions():
    recipe = DatasetJoinRecipe()
    df_left = pd.DataFrame({"id": [1, 2, 3], "status": ["active", "pending", "closed"]})
    df_right = pd.DataFrame({"id": [2, 3, 4], "status": ["pending", "closed", "new"]})

    inputs = {"left_dataframe": df_left, "right_dataframe": df_right}

    # Left Anti: only ids in left but NOT in right -> id 1
    config_left_anti = {
        "join_type": "left_anti",
        "conditions": [{"left": "id", "operator": "==", "right": "id"}]
    }
    res_l = recipe.execute(inputs=inputs, config=config_left_anti)
    df_l = res_l["dataframe"]
    assert list(df_l["id"]) == [1]
    assert "_merge" not in df_l.columns

    # Right Anti: only ids in right but NOT in left -> id 4
    config_right_anti = {
        "join_type": "right_anti",
        "conditions": [{"left": "id", "operator": "==", "right": "id"}]
    }
    res_r = recipe.execute(inputs=inputs, config=config_right_anti)
    df_r = res_r["dataframe"]
    assert list(df_r["id"]) == [4]
    assert "_merge" not in df_r.columns


def test_dataset_join_string_conditions_and_root_operator():
    recipe = DatasetJoinRecipe()
    df_users = pd.DataFrame({"user_id": [1, 2, 3], "tier": [10, 20, 30]})
    df_offers = pd.DataFrame({"offer_id": [101, 102], "min_tier": [15, 25]})

    # 1. String expression condition "tier >= min_tier"
    res1 = recipe.execute(
        inputs={"left_dataframe": df_users, "right_dataframe": df_offers},
        config={"join_type": "inner", "conditions": "tier >= min_tier"}
    )
    assert len(res1["dataframe"]) == 3

    # 2. JSON string conditions
    json_cond = '[{"left": "tier", "operator": ">=", "right": "min_tier"}]'
    res2 = recipe.execute(
        inputs={"left_dataframe": df_users, "right_dataframe": df_offers},
        config={"join_type": "inner", "conditions": json_cond}
    )
    assert len(res2["dataframe"]) == 3

    # 3. Root operator with left_on and right_on
    res3 = recipe.execute(
        inputs={"left_dataframe": df_users, "right_dataframe": df_offers},
        config={"join_type": "inner", "left_on": "tier", "right_on": "min_tier", "operator": ">="}
    )
    assert len(res3["dataframe"]) == 3


def test_dataset_join_all_indicator_aliases():
    recipe = DatasetJoinRecipe()
    df_a = pd.DataFrame({"id": [1, 2], "val": ["A", "B"]})
    df_b = pd.DataFrame({"id": [2, 3], "val": ["B", "C"]})

    # Test merge_indicator alias
    res_merge_ind = recipe.execute(
        inputs={"left_dataframe": df_a, "right_dataframe": df_b},
        config={"join_type": "outer", "on": "id", "merge_indicator": True}
    )
    assert "_merge" in res_merge_ind["dataframe"].columns
    assert set(res_merge_ind["dataframe"]["_merge"]) == {"left_only", "both", "right_only"}

    # Test add_merge_indicator alias with string "true"
    res_add_ind = recipe.execute(
        inputs={"left_dataframe": df_a, "right_dataframe": df_b},
        config={"join_type": "outer", "on": "id", "add_merge_indicator": "true"}
    )
    assert "_merge" in res_add_ind["dataframe"].columns


def test_schema_inference_with_indicator_aliases_and_string_conditions():
    from backend.app.workflows.schema_inference import WorkflowSchemaInferencer, NodeInferredSchema

    node_schemas = {
        "node_users": NodeInferredSchema(node_id="node_users", recipe_id="dataset", columns=["user_id", "tier"]),
        "node_offers": NodeInferredSchema(node_id="node_offers", recipe_id="dataset", columns=["offer_id", "min_tier"]),
    }
    incoming_edges = [
        {"source": "node_users", "target": "node_join", "target_handle": "left"},
        {"source": "node_offers", "target": "node_join", "target_handle": "right"},
    ]

    # Test schema inference with string condition and indicator alias
    schema = WorkflowSchemaInferencer._infer_dataset_join(
        node_id="node_join",
        recipe_id="dataset_join",
        config={"conditions": "tier >= min_tier", "merge_indicator": True},
        incoming_edges=incoming_edges,
        node_schemas=node_schemas,
    )

    port_names = list(schema.ports.keys())
    assert "joined" in port_names
    joined_port = schema.ports["joined"]
    assert "_merge" in joined_port.columns
    assert "user_id" in joined_port.columns
    assert "offer_id" in joined_port.columns


def test_sql_step_preserves_null_group_keys_and_aggregates():
    """Custom SQL Step must preserve groups with NULLs in GROUP BY columns and aggregate columns."""
    from backend.app.recipes.preprocessing.sql_step import SQLStepRecipe

    df_in = pd.DataFrame({
        "Region": ["North", "North", None, None],
        "Occupation": ["Pro", "Pro", None, "Skilled"],
        "OrderNumber": ["SO1", "SO2", "SO3", "SO4"],
        "OrderQuantity": [2, 3, 5, None],
        "ProductPrice": [10.0, 10.0, 20.0, 15.0],
        "ProductCost": [4.0, 4.0, 8.0, 5.0],
        "total_returns": [None, 2.0, None, None],
    })
    query = """
    SELECT
      Region,
      Occupation,
      COUNT(DISTINCT OrderNumber) AS total_orders,
      SUM(OrderQuantity) AS units_sold,
      ROUND(SUM(OrderQuantity * ProductPrice), 2) AS total_revenue,
      ROUND(SUM(OrderQuantity * (ProductPrice - ProductCost)), 2) AS total_profit,
      COALESCE(MAX(total_returns), 0) AS total_returns
    FROM df
    GROUP BY Region, Occupation
    """
    res = SQLStepRecipe().execute({"dataframe": df_in}, {"query": query})
    out = res["dataframe"]

    assert len(out) == 3
    assert int(out["total_orders"].sum()) == 4
    assert float(out["units_sold"].sum()) == 10.0
    assert out["total_returns"].tolist().count(0) == 2

    north_pro = out[out["Region"] == "North"].iloc[0]
    assert int(north_pro["total_orders"]) == 2
    assert float(north_pro["units_sold"]) == 5.0
    assert float(north_pro["total_revenue"]) == 50.0
    assert float(north_pro["total_profit"]) == 30.0
    assert float(north_pro["total_returns"]) == 2.0

    null_both = out[out["Region"].isna() & out["Occupation"].isna()].iloc[0]
    assert int(null_both["total_orders"]) == 1
    assert float(null_both["units_sold"]) == 5.0
    assert float(null_both["total_returns"]) == 0.0

    null_region_skilled = out[out["Region"].isna() & (out["Occupation"] == "Skilled")].iloc[0]
    assert int(null_region_skilled["total_orders"]) == 1
    assert pd.isna(null_region_skilled["units_sold"])
    assert float(null_region_skilled["total_returns"]) == 0.0


def test_dag_executor_left_join_joined_port_preserves_unmatched_nulls():
    """
    Left join connected via source_handle='joined' to Custom SQL Step must pass all
    left-joined rows (including unmatched NULLs), while split join / matched handle still
    pass matched rows only.
    """
    from backend.app.engine.execution.step_executor import NodeStepExecutor

    df_sales = pd.DataFrame({
        "ProductKey": [101, 102, 103],
        "TerritoryKey": [1, 1, 2],
        "OrderNumber": ["SO1", "SO2", "SO3"],
        "OrderQuantity": [2, 3, 4],
        "ProductPrice": [10.0, 20.0, 30.0],
        "ProductCost": [5.0, 10.0, 15.0],
        "Region": ["West", "East", None],
    })
    df_returns = pd.DataFrame({
        "ProductKey": [101],
        "TerritoryKey": [1],
        "total_returns": [1.0],
    })
    sql_query = """
    SELECT
      Region,
      COUNT(DISTINCT OrderNumber) AS total_orders,
      SUM(OrderQuantity) AS units_sold,
      ROUND(SUM(OrderQuantity * ProductPrice), 2) AS total_revenue,
      ROUND(SUM(OrderQuantity * (ProductPrice - ProductCost)), 2) AS total_profit,
      COALESCE(MAX(total_returns), 0) AS total_returns
    FROM df
    GROUP BY Region
    """

    nodes = [
        WorkflowNode(id="sales", recipe_id="csv_loader", config={"dataframe": df_sales}),
        WorkflowNode(id="returns", recipe_id="csv_loader", config={"dataframe": df_returns}),
        WorkflowNode(
            id="join_left",
            recipe_id="dataset_join",
            config={
                "join_type": "left",
                "conditions": [
                    {"left": "ProductKey", "right": "ProductKey"},
                    {"left": "TerritoryKey", "right": "TerritoryKey"},
                ],
            },
        ),
        WorkflowNode(id="sql_from_joined", recipe_id="sql_step", config={"query": sql_query}),
        WorkflowNode(id="sql_from_matched", recipe_id="sql_step", config={"query": sql_query}),
        WorkflowNode(
            id="join_split",
            recipe_id="dataset_join",
            config={"join_type": "split", "on": "ProductKey"},
        ),
        WorkflowNode(id="sql_from_split_joined", recipe_id="sql_step", config={"query": sql_query}),
    ]
    edges = [
        WorkflowEdge(source="sales", target="join_left", source_handle="output", target_handle="left"),
        WorkflowEdge(source="returns", target="join_left", source_handle="output", target_handle="right"),
        WorkflowEdge(source="join_left", target="sql_from_joined", source_handle="joined", target_handle="input"),
        WorkflowEdge(source="join_left", target="sql_from_matched", source_handle="matched", target_handle="input"),
        WorkflowEdge(source="sales", target="join_split", source_handle="output", target_handle="left"),
        WorkflowEdge(source="returns", target="join_split", source_handle="output", target_handle="right"),
        WorkflowEdge(source="join_split", target="sql_from_split_joined", source_handle="joined", target_handle="input"),
    ]

    exec_id = "test_dag_joined_left_and_split"
    res = DAGExecutor.execute_workflow(execution_id=exec_id, workflow=WorkflowGraph(nodes=nodes, edges=edges))
    assert res.status == "SUCCESS"

    # source_handle='joined' on left join receives all 3 rows (including 2 unmatched NULL total_returns)
    sql_joined_df = NodeStepExecutor.load_node_output(exec_id, "sql_from_joined")["dataframe"]
    assert len(sql_joined_df) == 3
    assert int(sql_joined_df["total_orders"].sum()) == 3
    assert float(sql_joined_df["units_sold"].sum()) == 9.0
    assert float(sql_joined_df["total_revenue"].sum()) == 200.0
    assert float(sql_joined_df["total_profit"].sum()) == 100.0
    assert int((sql_joined_df["total_returns"] == 0).sum()) == 2

    # source_handle='matched' on left join still yields matched rows only (1 row)
    sql_matched_df = NodeStepExecutor.load_node_output(exec_id, "sql_from_matched")["dataframe"]
    assert len(sql_matched_df) == 1
    assert float(sql_matched_df["units_sold"].sum()) == 2.0

    # source_handle='joined' on split join yields matched rows only (1 row)
    sql_split_df = NodeStepExecutor.load_node_output(exec_id, "sql_from_split_joined")["dataframe"]
    assert len(sql_split_df) == 1
    assert float(sql_split_df["units_sold"].sum()) == 2.0


@pytest.mark.asyncio
async def test_step_executor_left_join_joined_port_preserves_unmatched_nulls():
    """
    NodeStepExecutor.execute_node_step must pass the full left-joined DataFrame (not
    matched_dataframe) across source_handle='joined' into a downstream Custom SQL Step.
    """
    import uuid
    import shutil
    from backend.app.engine.execution.step_executor import NodeStepExecutor
    from backend.app.infrastructure.storage.storage_manager import storage_manager

    session_id = f"test_left_join_sql_{uuid.uuid4().hex[:8]}"
    try:
        df_sales = pd.DataFrame({
            "ProductKey": [101, 102, 103],
            "OrderNumber": ["SO1", "SO2", "SO3"],
            "OrderQuantity": [2, 3, 4],
            "ProductPrice": [10.0, 20.0, 30.0],
            "Region": ["West", "East", None],
        })
        df_returns = pd.DataFrame({
            "ProductKey": [101],
            "total_returns": [1.0],
        })

        NodeStepExecutor.save_node_output(session_id, "n_sales", "csv_loader", {"dataframe": df_sales})
        NodeStepExecutor.save_node_output(session_id, "n_ret", "csv_loader", {"dataframe": df_returns})

        nodes = [
            {"id": "n_sales", "recipe_id": "csv_loader"},
            {"id": "n_ret", "recipe_id": "csv_loader"},
            {"id": "n_join", "recipe_id": "dataset_join"},
            {"id": "n_sql", "recipe_id": "sql_step"},
        ]
        edges = [
            {"source": "n_sales", "target": "n_join", "source_handle": "output", "target_handle": "left"},
            {"source": "n_ret", "target": "n_join", "source_handle": "output", "target_handle": "right"},
            {"source": "n_join", "target": "n_sql", "source_handle": "joined", "target_handle": "input"},
        ]
        node_configs = {
            "n_join": {
                "join_type": "left",
                "conditions": [{"left": "ProductKey", "right": "ProductKey"}],
            },
            "n_sql": {
                "query": """
                    SELECT
                      Region,
                      COUNT(DISTINCT OrderNumber) AS total_orders,
                      SUM(OrderQuantity) AS units_sold,
                      COALESCE(MAX(total_returns), 0) AS total_returns
                    FROM df
                    GROUP BY Region
                """
            },
        }

        resp = await NodeStepExecutor.execute_node_step(
            target_node_id="n_sql",
            nodes=nodes,
            edges=edges,
            node_configs=node_configs,
            session_id=session_id,
        )
        assert resp.success is True, f"Failed: {resp.error_message}"
        assert resp.row_count == 3

        sql_df = NodeStepExecutor.load_node_output(session_id, "n_sql")["dataframe"]
        assert float(sql_df["units_sold"].sum()) == 9.0
        assert int(sql_df["total_orders"].sum()) == 3
        assert int((sql_df["total_returns"] == 0).sum()) == 2
    finally:
        sdir = storage_manager.get_absolute_path("test_sessions") / session_id
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)






