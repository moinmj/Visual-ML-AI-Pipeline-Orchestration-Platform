"""
Tests for CSV encoding fallbacks (utf-8-sig -> cp1252 -> latin-1) in StorageManager.read_dataframe.
"""
import uuid
from pathlib import Path

from backend.app.infrastructure.storage import ozone_client
from backend.app.infrastructure.storage.storage_manager import StorageManager


def test_read_dataframe_handles_utf8_bom_cp1252_and_latin1(tmp_path, monkeypatch):
    mgr = StorageManager()
    mgr.base_dir = tmp_path

    # 1. UTF-8 with BOM
    bom_rel = f"datasets/{uuid.uuid4().hex}_bom.csv"
    bom_abs = tmp_path / bom_rel
    bom_abs.parent.mkdir(parents=True, exist_ok=True)
    bom_abs.write_bytes("CustomerKey,Name\n1,Alice\n".encode("utf-8-sig"))
    df_bom = mgr.read_dataframe(bom_rel)
    assert list(df_bom.columns) == ["CustomerKey", "Name"]
    assert df_bom.iloc[0]["Name"] == "Alice"

    # 2. Windows-1252 / Latin-1 characters (like AdventureWorks 'JÉSUS') on local disk
    cp_rel = f"datasets/{uuid.uuid4().hex}_cp1252.csv"
    cp_bytes = "CustomerKey,FirstName\n29483,J\xc9SUS\n".encode("latin-1")
    (tmp_path / cp_rel).write_bytes(cp_bytes)
    df_local = mgr.read_dataframe(cp_rel)
    assert df_local.iloc[0]["FirstName"] == "JÉSUS"

    # 3. Same cp1252/latin-1 bytes coming via Ozone s3:// path (BytesIO rewind check)
    monkeypatch.setattr(ozone_client, "get_file_bytes_from_ozone", lambda key, tid: cp_bytes)
    df_s3 = mgr.read_dataframe("s3://test-bucket/t1/datasets/cust.csv", tenant_id=1)
    assert df_s3.iloc[0]["FirstName"] == "JÉSUS"

    # 4. Byte 0x81 invalid in both utf-8 and cp1252 -> succeeds via latin-1
    l1_rel = f"datasets/{uuid.uuid4().hex}_latin1_0x81.csv"
    (tmp_path / l1_rel).write_bytes(b"col\nval\x81x\n")
    df_l1 = mgr.read_dataframe(l1_rel)
    assert df_l1.iloc[0]["col"] == "val\x81x"
