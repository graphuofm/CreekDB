package creekdb

// Driver test of the Go binding, on the GPU with a database on disk. Run by ctest as bindings.go
// through tools/bindings/run_driver_test.sh, which sets CREEKDB_TEST_DATA and CREEKDB_TEST_DIR.

import (
	"errors"
	"math/big"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func config() Config {
	return Config{GPUMemoryLimit: 1 << 30}
}

func must[T any](t *testing.T) func(T, error) T {
	t.Helper()
	return func(v T, err error) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func same(t *testing.T, actual, expected any) {
	t.Helper()
	if !reflect.DeepEqual(actual, expected) {
		t.Fatalf("expected %#v, got %#v", expected, actual)
	}
}

func failsWith(t *testing.T, err error, part string) {
	t.Helper()
	var failure *Error
	if !errors.As(err, &failure) {
		t.Fatalf("expected an *Error mentioning %q, got %v", part, err)
	}
	if !strings.Contains(failure.Message, part) {
		t.Fatalf("expected a message mentioning %q, got %q", part, failure.Message)
	}
}

func big10(text string) *big.Int {
	i, _ := new(big.Int).SetString(text, 10)
	return i
}

func TestDriver(t *testing.T) {
	data := os.Getenv("CREEKDB_TEST_DATA")
	path := os.Getenv("CREEKDB_TEST_DIR") + "/db"
	if Version() == "" {
		t.Fatal("no version")
	}

	db := must[*Database](t)(Open(path, config()))
	conn := must[*Connection](t)(db.Connect())
	exec := func(text string) {
		t.Helper()
		must[*QueryResult](t)(conn.Query(text)).Close()
	}

	// Create and load.
	exec("CREATE NODE TABLE Person(id INT64 PRIMARY KEY, name STRING, age INT32, score DOUBLE, born DATE)")
	exec("CREATE REL TABLE Knows(FROM Person TO Person, since INT64)")
	exec("COPY Person FROM '" + data + "/person.csv' (HEADER=true)")
	exec("COPY Knows FROM '" + data + "/knows.csv' (HEADER=true)")

	// Query: rows, columns, types.
	r := must[*QueryResult](t)(conn.Query(
		"MATCH (a:Person)-[k:Knows]->(b:Person) RETURN a.name AS a, b.name AS b, k.since AS since ORDER BY since"))
	same(t, r.NumRows(), uint64(4))
	same(t, r.NumColumns(), uint64(3))
	same(t, must[[]string](t)(r.ColumnNames()), []string{"a", "b", "since"})
	same(t, must[[]string](t)(r.ColumnTypes()), []string{"STRING", "STRING", "INT64"})
	same(t, must[[][]any](t)(r.Rows())[0], []any{"Ada", "Bob", int64(2010)})
	same(t, must[any](t)(r.Value(3, 1)), any("Dee"))
	if r.ExecutionTimeMs() < 0 || r.CompileTimeMs() < 0 {
		t.Fatal("negative times")
	}
	if !strings.Contains(r.String(), "Ada|Bob|2010") {
		t.Fatal(r.String())
	}
	rows := 0
	for r.Next() {
		row := must[[]any](t)(r.Row())
		if rows == 0 {
			same(t, row[0], any("Ada"))
		}
		rows++
	}
	same(t, rows, 4)
	_, err := r.Row()
	failsWith(t, err, "not on a row")
	_, err = r.Value(99, 0)
	if err == nil {
		t.Fatal("a row out of range should fail")
	}
	r.Close()

	// Value types.
	r = must[*QueryResult](t)(conn.Query(`RETURN NULL AS n, true AS b, CAST(7 AS INT8) AS i8, CAST(250 AS UINT8) AS u8,
		9007199254740993 AS big, CAST(18446744073709551615 AS UINT64) AS u64,
		CAST(-170141183460469231731687303715884105728 AS INT128) AS i128,
		CAST(1.5 AS FLOAT) AS f, 2.25 AS d, CAST('12.50' AS DECIMAL(6,2)) AS dec, 'tëxt😀' AS s, BLOB('ab') AS bin,
		UUID('a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11') AS id, DATE('2024-02-29') AS day,
		TIMESTAMP('2024-02-29 12:00:00.123456') AS ts, INTERVAL('1 month 2 days') AS iv, [1, 2, 3] AS l,
		{x: 1, y: 'two'} AS st, MAP(['k'], [1]) AS m`))
	row := must[[][]any](t)(r.Rows())[0]
	same(t, row[0], nil)
	same(t, row[1], any(true))
	same(t, row[2], any(int8(7)))
	same(t, row[3], any(uint8(250)))
	same(t, row[4], any(int64(9007199254740993)))
	same(t, row[5], any(uint64(18446744073709551615)))
	same(t, row[6], any(big10("-170141183460469231731687303715884105728")))
	same(t, row[7], any(float32(1.5)))
	same(t, row[8], any(2.25))
	same(t, row[9], any(Decimal("12.50")))
	same(t, row[10], any("tëxt😀"))
	same(t, row[11], any([]byte{97, 98}))
	same(t, row[12], any("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"))
	same(t, row[13], any(Date(19782)))
	same(t, row[13].(Date).Time().Format("2006-01-02"), "2024-02-29")
	same(t, row[14].(time.Time).Format(time.RFC3339Nano), "2024-02-29T12:00:00.123456Z")
	same(t, row[15], any(Interval{1, 2, 0}))
	same(t, row[16], any([]any{int64(1), int64(2), int64(3)}))
	same(t, row[17], any(map[string]any{"x": int64(1), "y": "two"}))
	same(t, row[18], any([]MapEntry{{"k", int64(1)}}))
	r.Close()

	// A node, a relationship, a path.
	r = must[*QueryResult](t)(conn.Query(
		"MATCH p = (a:Person)-[k:Knows]->(b:Person) WHERE a.id = 1 AND b.id = 2 RETURN a, k, p, id(a)"))
	row = must[[][]any](t)(r.Rows())[0]
	node := row[0].(map[string]any)
	same(t, node["name"], any("Ada"))
	same(t, node["_LABEL"], any("Person"))
	same(t, row[1].(map[string]any)["since"], any(int64(2010)))
	same(t, len(row[2].(map[string]any)["_NODES"].([]any)), 2)
	same(t, row[3].(InternalID).Offset, uint64(0))
	r.Close()

	// Prepared statement with parameters.
	byAge := must[*PreparedStatement](t)(conn.Prepare("MATCH (p:Person) WHERE p.age >= $min RETURN p.name ORDER BY p.id"))
	r = must[*QueryResult](t)(conn.Execute(byAge, Params{"min": 35}))
	same(t, must[[][]any](t)(r.Rows()), [][]any{{"Ada"}, {"Cid"}})
	r.Close()
	r = must[*QueryResult](t)(conn.Execute(byAge, Params{"$min": int64(40)}))
	same(t, must[[][]any](t)(r.Rows()), [][]any{{"Cid"}})
	r.Close()
	byAge.ClearBindings()

	// A batch: one execution for all the sets, with the column q.
	r = must[*QueryResult](t)(conn.ExecuteBatch(byAge, []Params{{"min": 35}, {"min": 40}, {"min": 100}}))
	same(t, must[[]string](t)(r.ColumnNames()), []string{"q", "p.name"})
	same(t, must[[][]any](t)(r.Rows()), [][]any{{int64(0), "Ada"}, {int64(0), "Cid"}, {int64(1), "Cid"}})
	r.Close()
	same(t, byAge.BatchSize(), uint64(0))
	_, err = conn.ExecuteBatch(byAge, nil)
	failsWith(t, err, "empty")
	// A set that cannot be bound fails the call and leaves nothing for the next one (review W19).
	_, err = conn.ExecuteBatch(byAge, []Params{{"min": 35}, {"min": "a\x00b"}})
	failsWith(t, err, "NUL")
	same(t, byAge.BatchSize(), uint64(0))
	r = must[*QueryResult](t)(conn.ExecuteBatch(byAge, []Params{{"min": 40}}))
	same(t, must[[][]any](t)(r.Rows()), [][]any{{int64(0), "Cid"}})
	r.Close()
	byAge.Close()
	_, err = conn.Execute(byAge, nil)
	if !errors.Is(err, errClosed) {
		t.Fatal("a closed statement should fail")
	}

	// Each parameter type reaches the engine and comes back with the same value.
	echo := must[*PreparedStatement](t)(conn.Prepare("RETURN $v AS v"))
	for _, v := range []any{nil, true, int8(-7), int16(-300), int32(70000), int64(-1 << 63), uint8(255), uint16(65535),
		uint32(4294967295), uint64(18446744073709551615), big10("-170141183460469231731687303715884105728"),
		big10("340282366920938463463374607431768211455"), big10("170141183460469231731687303715884105727"),
		float32(1.5), -2.5, "héllo😀", []byte{1, 0, 255}, Date(-1), Interval{1, 2, 3},
		time.Date(1969, 12, 31, 23, 59, 59, 999999000, time.UTC),
		time.Date(2024, 1, 2, 3, 4, 5, 123456789, time.UTC),
		[]any{int64(1), int64(2)}, map[string]any{"a": int64(1), "b": "x"}} {
		r = must[*QueryResult](t)(conn.Execute(echo, Params{"v": v}))
		same(t, must[any](t)(r.Value(0, 0)), v)
		r.Close()
	}
	r = must[*QueryResult](t)(conn.Execute(echo, Params{"v": []string{"a", "b"}}))
	same(t, must[any](t)(r.Value(0, 0)), any([]any{"a", "b"}))
	r.Close()
	failsWith(t, echo.Bind("v", struct{}{}), "cannot be a parameter")
	failsWith(t, echo.Bind("v", "a\x00b"), "NUL")
	failsWith(t, echo.Bind("v", new(big.Int).Lsh(big.NewInt(1), 130)), "128 bits")
	echo.Close()

	// Several statements in one call; a write.
	r = must[*QueryResult](t)(conn.Query("RETURN 1 AS a; RETURN 2 AS b"))
	next := must[*QueryResult](t)(r.NextResult())
	same(t, must[any](t)(next.Value(0, 0)), any(int64(2)))
	if must[*QueryResult](t)(next.NextResult()) != nil {
		t.Fatal("no third statement")
	}
	next.Close()
	r.Close()
	exec("CREATE (:Person {id: 5, name: 'Eve', age: 22})")

	// Errors carry the database's message.
	_, err = conn.Query("MATCH (p:Person RETURN p")
	failsWith(t, err, "Parser")
	_, err = conn.Query("MATCH (p:Nope) RETURN p")
	failsWith(t, err, "Nope")
	_, err = conn.Prepare("MATCH (p:Nope) WHERE p.x = $x RETURN p")
	failsWith(t, err, "Nope")
	_, err = conn.Query("CREATE (:Person {id: 5, name: 'dup'})")
	failsWith(t, err, "5")
	_, err = Open("/proc/nope/db", config())
	failsWith(t, err, "")

	// Goroutines change OS threads. Many of them, each with its own connection, read and fail on
	// whichever thread they land on: the results must be right and each error must be its own.
	var wg sync.WaitGroup
	failures := make(chan string, 16)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c, err := db.Connect()
			if err != nil {
				failures <- err.Error()
				return
			}
			defer c.Close()
			for j := 0; j < 5; j++ {
				res, err := c.Query("MATCH (p:Person) RETURN count(*)")
				if err != nil {
					failures <- err.Error()
					return
				}
				time.Sleep(time.Millisecond) // lets the scheduler move this goroutine
				if v, err := res.Value(0, 0); err != nil || v != any(int64(5)) {
					failures <- "wrong count"
				}
				res.Close()
				_, err = c.Query("MATCH (x:Missing" + string(rune('A'+i)) + ") RETURN x")
				if err == nil || !strings.Contains(err.Error(), "Missing"+string(rune('A'+i))) {
					failures <- "an error of another call: " + err.Error()
				}
			}
		}()
	}
	wg.Wait()
	close(failures)
	for failure := range failures {
		t.Error(failure)
	}

	conn.Close()
	conn.Close() // twice is harmless
	_, err = conn.Query("RETURN 1")
	if !errors.Is(err, errClosed) {
		t.Fatal("a closed connection should fail")
	}
	// Closing the database closes a connection left open.
	left := must[*Connection](t)(db.Connect())
	db.Close()
	_, err = left.Query("RETURN 1")
	if !errors.Is(err, errClosed) {
		t.Fatal("a connection of a closed database should fail")
	}
	_, err = db.Connect()
	if !errors.Is(err, errClosed) {
		t.Fatal("a closed database should fail")
	}

	// What was written is there after reopening.
	db = must[*Database](t)(Open(path, config()))
	defer db.Close()
	conn = must[*Connection](t)(db.Connect())
	defer conn.Close()
	r = must[*QueryResult](t)(conn.Query("MATCH (p:Person) WHERE p.id >= 4 RETURN p.name, p.age ORDER BY p.id"))
	defer r.Close()
	same(t, must[[][]any](t)(r.Rows()), [][]any{{"Dee", int32(30)}, {"Eve", int32(22)}})
}
