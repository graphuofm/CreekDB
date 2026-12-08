CREATE NODE TABLE Person(id INT64, name STRING, age INT64, score DOUBLE, birthday DATE, PRIMARY KEY(id));
CREATE NODE TABLE City(id INT64, name STRING, population INT64, PRIMARY KEY(id));
CREATE REL TABLE Knows(FROM Person TO Person, since INT64, weight DOUBLE);
CREATE REL TABLE LivesIn(FROM Person TO City);
