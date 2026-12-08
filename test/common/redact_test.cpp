// redactSecrets (review S2): statement text as it is recorded keeps no credentials.
#include <gtest/gtest.h>

#include "common/redact.h"

namespace creekdb {

TEST(RedactTest, ConninfoAndUrls) {
    EXPECT_EQ(redactSecrets("ATTACH 'host=h dbname=d user=u password=hunter2 port=5' AS p (dbtype postgres)"),
              "ATTACH 'host=h dbname=d user=u password=*** port=5' AS p (dbtype postgres)");
    EXPECT_EQ(redactSecrets("ATTACH 'host=h sslpassword=x PASSWORD = \"a b\" user=u' AS p"),
              "ATTACH 'host=h sslpassword=*** PASSWORD = \"***\" user=u' AS p");
    EXPECT_EQ(redactSecrets("ATTACH 'postgresql://alice:s3cret@db.example/x?password=y&sslmode=require' AS p"),
              "ATTACH 'postgresql://alice:***@db.example/x?password=***&sslmode=require' AS p");
    EXPECT_EQ(redactSecrets("LOAD FROM 'https://alice@h/f.csv' RETURN *"), "LOAD FROM 'https://alice@h/f.csv' RETURN *");
    EXPECT_EQ(redactSecrets("ATTACH 'x' AS s (dbtype duckdb, s3_secret_access_key 'abc', s3_access_key_id 'k')"),
              "ATTACH 'x' AS s (dbtype duckdb, s3_secret_access_key '***', s3_access_key_id 'k')");
    EXPECT_EQ(redactSecrets("CALL api_key='sk-1'; CALL s3_session_token = 'tok'"),
              "CALL api_key='***'; CALL s3_session_token = '***'");
    // Doubled and escaped quotes inside the value belong to it.
    EXPECT_EQ(redactSecrets("password='it''s' user=u"), "password='***' user=u");
    EXPECT_EQ(redactSecrets("password=\"a\\\"b\" user=u"), "password=\"***\" user=u");
    // Ordinary statements are unchanged.
    EXPECT_EQ(redactSecrets("MATCH (n:User) RETURN n.password, n.token"), "MATCH (n:User) RETURN n.password, n.token");
    EXPECT_EQ(redactSecrets("RETURN tokenize('a b')"), "RETURN tokenize('a b')");
    EXPECT_EQ(redactSecrets(""), "");
}

} // namespace creekdb
