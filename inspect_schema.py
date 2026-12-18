from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymysql
import yaml

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"
OUTPUT_PATH = ROOT / "schema_structure.json"


def fail(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        fail("Missing config.yaml. Copy config.yaml.example and fill in read-only credentials.")
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    mysql = config.get("mysql") or {}
    required = ("host", "port", "user", "password")
    if any(not mysql.get(key) for key in required):
        fail("Please fill in mysql.host, port, user and password in config.yaml.")
    if str(mysql.get("user", "")).startswith("YOUR_"):
        fail("Replace the placeholder read-only credentials in config.yaml.")
    return config


def fetch_all(cursor, query: str, params: tuple) -> list[dict]:
    cursor.execute(query, params)
    return list(cursor.fetchall())


def inspect() -> dict:
    config = load_config()
    mysql = config["mysql"]
    tables = (config.get("inspection") or {}).get("tables") or []
    if not tables:
        fail("No tables configured for inspection.")

    connection = pymysql.connect(
        host=mysql["host"],
        port=int(mysql["port"]),
        user=mysql["user"],
        password=mysql["password"],
        charset=mysql.get("charset", "utf8mb4"),
        connect_timeout=int(mysql.get("connect_timeout", 10)),
        read_timeout=int(mysql.get("read_timeout", 30)),
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=True,
    )

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "metadata_only_no_business_rows",
        "tables": [],
    }

    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT VERSION() AS mysql_version")
            result["mysql_version"] = cursor.fetchone()["mysql_version"]

            for item in tables:
                schema = str(item["schema"])
                table = str(item["table"])
                table_result = {"schema": schema, "table": table}

                metadata = fetch_all(
                    cursor,
                    """
                    SELECT table_type, engine, table_collation, table_comment
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_name = %s
                    """,
                    (schema, table),
                )
                if not metadata:
                    table_result["status"] = "missing_or_not_visible"
                    result["tables"].append(table_result)
                    continue

                table_result["status"] = "ok"
                table_result["metadata"] = metadata[0]
                table_result["columns"] = fetch_all(
                    cursor,
                    """
                    SELECT ordinal_position, column_name, column_type, is_nullable,
                           column_default, column_key, extra, column_comment
                    FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY ordinal_position
                    """,
                    (schema, table),
                )
                table_result["indexes"] = fetch_all(
                    cursor,
                    """
                    SELECT index_name, non_unique, seq_in_index, column_name, index_type
                    FROM information_schema.statistics
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY index_name, seq_in_index
                    """,
                    (schema, table),
                )
                table_result["foreign_keys"] = fetch_all(
                    cursor,
                    """
                    SELECT constraint_name, column_name, referenced_table_schema,
                           referenced_table_name, referenced_column_name
                    FROM information_schema.key_column_usage
                    WHERE table_schema = %s AND table_name = %s
                      AND referenced_table_name IS NOT NULL
                    ORDER BY constraint_name, ordinal_position
                    """,
                    (schema, table),
                )
                result["tables"].append(table_result)
    finally:
        connection.close()

    return result


def main() -> None:
    try:
        result = inspect()
    except pymysql.MySQLError:
        fail("Database inspection failed. Check network access, read-only credentials and privileges on both schemas.")
    OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_count = sum(item.get("status") == "ok" for item in result["tables"])
    print(f"Metadata inspection complete: {ok_count}/{len(result['tables'])} tables visible.")
    print(f"Output: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
