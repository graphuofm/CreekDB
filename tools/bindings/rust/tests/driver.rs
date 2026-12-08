//! Driver test of the Rust binding, on the GPU with a database on disk. Run by ctest as bindings.rust
//! through tools/bindings/run_driver_test.sh, which sets CREEKDB_TEST_DATA and CREEKDB_TEST_DIR.
use creekdb::{Config, Connection, Database, Value};

fn config() -> Config {
    Config { gpu_memory_limit: 1 << 30, ..Config::default() }
}

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| s.to_string()).collect()
}

fn s(text: &str) -> Value {
    Value::String(text.to_string())
}

#[test]
fn system_config_size() {
    // A mismatch would mean the struct in ffi.rs drifted from the header.
    let c = unsafe { creekdb::ffi::creekdb_default_system_config() };
    assert_eq!(c.struct_size as usize, std::mem::size_of::<creekdb::ffi::creekdb_system_config>());
}

#[test]
fn driver() {
    let data = std::env::var("CREEKDB_TEST_DATA").unwrap();
    let dir = std::env::var("CREEKDB_TEST_DIR").unwrap();
    let path = format!("{dir}/db");
    assert!(!creekdb::version().is_empty());

    {
        let db = Database::open(&path, config()).unwrap();
        let conn = Connection::new(&db).unwrap();

        {
            // Create and load.
            conn.query("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)").unwrap();
            conn.query("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)").unwrap();
            conn.query(&format!("COPY Person FROM '{data}/person.csv' (HEADER=true)")).unwrap();
            conn.query(&format!("COPY Knows FROM '{data}/knows.csv' (HEADER=true)")).unwrap();

            // Query: rows, columns, types.
            let r = conn
                .query("MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, k.since AS since ORDER BY since")
                .unwrap();
            assert_eq!(r.num_rows(), 4);
            assert_eq!(r.num_columns(), 3);
            assert_eq!(r.column_names().unwrap(), strings(&["a", "b", "since"]));
            assert_eq!(r.column_types().unwrap(), strings(&["STRING", "STRING", "INT64"]));
            assert_eq!(r.rows().unwrap()[0], vec![s("Ada"), s("Bob"), Value::Int64(2010)]);
            assert_eq!(r.value(3, 1).unwrap(), s("Dee"));
            assert_eq!(r.iter().count(), 4);
            assert!(r.execution_time_ms() >= 0.0 && r.compile_time_ms() >= 0.0);
            assert!(r.to_string().contains("Ada|Bob|2010"));
            assert!(r.value(99, 0).is_err());

            // Value types.
            let r = conn
                .query(
                    "RETURN NULL AS n, true AS b, CAST(7 AS INT8) AS i8, CAST(250 AS UINT8) AS u8, \
                     9007199254740993 AS big, CAST(18446744073709551615 AS UINT64) AS u64, \
                     CAST(-170141183460469231731687303715884105728 AS INT128) AS i128, \
                     CAST(1.5 AS FLOAT) AS f, 2.25 AS d, CAST('12.50' AS DECIMAL(6,2)) AS dec, 'tëxt😀' AS s, BLOB('ab') AS bin, \
                     UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS id, DATE('2024-02-29') AS day, \
                     TIMESTAMP('2024-02-29 12:00:00.123456') AS ts, INTERVAL('1 month 2 days') AS iv, [1, 2, 3] AS l, \
                     {x: 1, y: 'two'} AS st, MAP(['k'], [1]) AS m",
                )
                .unwrap();
            let row = r.rows().unwrap().remove(0);
            assert_eq!(row[0], Value::Null);
            assert_eq!(row[1], Value::Bool(true));
            assert_eq!(row[2], Value::Int8(7));
            assert_eq!(row[3], Value::UInt8(250));
            assert_eq!(row[4], Value::Int64(9007199254740993));
            assert_eq!(row[5], Value::UInt64(u64::MAX));
            assert_eq!(row[6], Value::Int128(i128::MIN));
            assert_eq!(row[7], Value::Float(1.5));
            assert_eq!(row[8], Value::Double(2.25));
            assert_eq!(row[9], Value::Decimal("12.50".to_string()));
            assert_eq!(row[10], s("tëxt😀"));
            assert_eq!(row[11], Value::Blob(vec![97, 98]));
            assert_eq!(row[12], Value::Uuid("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11".to_string()));
            assert_eq!(row[13], Value::Date(19782));
            assert_eq!(row[14], Value::Timestamp(1709208000123456));
            assert_eq!(row[15], Value::Interval { months: 1, days: 2, micros: 0 });
            assert_eq!(row[16], Value::List(vec![Value::Int64(1), Value::Int64(2), Value::Int64(3)]));
            assert_eq!(row[17], Value::Struct(vec![("x".to_string(), Value::Int64(1)), ("y".to_string(), s("two"))]));
            assert_eq!(row[18], Value::Map(vec![(s("k"), Value::Int64(1))]));
            drop(r);

            // A node, a relationship, a path.
            let r = conn
                .query("MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 AND b.id = 2 RETURN a, k, p, id(a)")
                .unwrap();
            let row = r.rows().unwrap().remove(0);
            assert!(matches!(row[0], Value::Node(_)));
            assert_eq!(row[0].field("name"), Some(&s("Ada")));
            assert_eq!(row[0].field("_LABEL"), Some(&s("Person")));
            assert!(matches!(row[1], Value::Rel(_)));
            assert_eq!(row[1].field("since"), Some(&Value::Int64(2010)));
            assert!(matches!(row[2].field("_NODES"), Some(Value::List(nodes)) if nodes.len() == 2));
            assert!(matches!(row[3], Value::InternalId { offset: 0, .. }));

            // Prepared statement with parameters.
            let mut by_age = conn.prepare("MATCH (p:Person) WHERE p.age >= $min RETURN p.name ORDER BY p.id").unwrap();
            by_age.bind("min", 35_i64).unwrap();
            assert_eq!(conn.execute(&mut by_age).unwrap().rows().unwrap(), vec![vec![s("Ada")], vec![s("Cid")]]);
            by_age.bind("$min", 40_i32).unwrap();
            assert_eq!(conn.execute(&mut by_age).unwrap().rows().unwrap(), vec![vec![s("Cid")]]);
            by_age.clear_bindings();

            // A batch: one execution for all the sets, with the column q.
            by_age.add_batch(&[("min", Value::from(35_i64))]).unwrap();
            by_age.add_batch(&[("min", Value::from(40_i64))]).unwrap();
            by_age.add_batch(&[("min", Value::from(100_i64))]).unwrap();
            assert_eq!(by_age.batch_size(), 3);
            {
                let batch = conn.execute_batch(&mut by_age).unwrap();
                assert_eq!(batch.column_names().unwrap(), strings(&["q", "p.name"]));
                assert_eq!(
                    batch.rows().unwrap(),
                    vec![
                        vec![Value::Int64(0), s("Ada")],
                        vec![Value::Int64(0), s("Cid")],
                        vec![Value::Int64(1), s("Cid")]
                    ]
                );
            }
            assert_eq!(by_age.batch_size(), 0);
            assert!(conn.execute_batch(&mut by_age).is_err()); // the batch is empty

            // Each parameter type reaches the engine and comes back with the same value.
            let mut echo = conn.prepare("RETURN $v AS v").unwrap();
            for value in [
                Value::Null,
                Value::Bool(true),
                Value::Int8(-7),
                Value::Int16(-300),
                Value::Int32(70000),
                Value::Int64(i64::MIN),
                Value::UInt8(255),
                Value::UInt16(65535),
                Value::UInt32(u32::MAX),
                Value::UInt64(u64::MAX),
                Value::Int128(i128::MIN),
                Value::UInt128(u128::MAX),
                Value::Float(1.5),
                Value::Double(-2.5),
                s("héllo😀"),
                Value::Blob(vec![1, 0, 255]),
                Value::Date(-1),
                Value::Timestamp(-1),
                Value::TimestampSec(5),
                Value::TimestampMs(6),
                Value::TimestampNs(7),
                Value::TimestampTz(8),
                Value::Interval { months: 1, days: 2, micros: 3 },
                Value::List(vec![Value::Int64(1), Value::Int64(2)]),
                Value::Struct(vec![("a".to_string(), Value::Int64(1)), ("b".to_string(), s("x"))]),
            ] {
                echo.bind("v", value.clone()).unwrap();
                assert_eq!(conn.execute(&mut echo).unwrap().value(0, 0).unwrap(), value);
            }
            assert_eq!(creekdb::format_value(&Value::Int64(5)).unwrap(), "5");
            assert!(echo.bind("v", "a\0b").is_err());
            assert!(echo.bind("v", Value::Period { start: 0, end: 1 }).is_err());
            echo.bind("v", Option::<i64>::None).unwrap();
            assert_eq!(conn.execute(&mut echo).unwrap().value(0, 0).unwrap(), Value::Null);

            // Several statements in one call; a write.
            let r = conn.query("RETURN 1 AS a; RETURN 2 AS b").unwrap();
            let next = r.next_result().unwrap().unwrap();
            assert_eq!(next.value(0, 0).unwrap(), Value::Int64(2));
            assert!(next.next_result().unwrap().is_none());
            conn.query("CREATE (:Person {id: 5, name: 'Eve', age: 22})").unwrap();

            // Errors carry the database's message.
            assert!(conn.query("MATCH (p:Person RETURN p").err().unwrap().message.contains("Parser"));
            assert!(conn.query("MATCH (p:Nope) RETURN p").err().unwrap().message.contains("Nope"));
            assert!(conn.prepare("MATCH (p:Nope) WHERE p.x = $x RETURN p").err().is_some());
            assert!(conn.query("CREATE (:Person {id: 5, name: 'dup'})").is_err());

        }

        // A connection moves to another thread, and a second one runs next to it.
        std::thread::scope(|scope| {
            let moved = scope.spawn(move || conn.query("RETURN 41 + 1").unwrap().value(0, 0).unwrap());
            let other = scope.spawn(|| {
                let conn = Connection::new(&db).unwrap();
                let value = conn.query("MATCH (p:Person) RETURN count(*)").unwrap().value(0, 0).unwrap();
                value
            });
            assert_eq!(moved.join().unwrap(), Value::Int64(42));
            assert_eq!(other.join().unwrap(), Value::Int64(5));
        });
    }

    // What was written is there after reopening.
    let db = Database::open(&path, config()).unwrap();
    let conn = Connection::new(&db).unwrap();
    let r = conn.query("MATCH (p:Person) WHERE p.id >= 4 RETURN p.name, p.age ORDER BY p.id").unwrap();
    assert_eq!(
        r.rows().unwrap(),
        vec![vec![s("Dee"), Value::Int32(30)], vec![s("Eve"), Value::Int32(22)]]
    );

    assert!(Database::open("/proc/nope/db", config()).is_err());
}
