COPY Person FROM "${DATASET_DIR}/person.csv" (HEADER=true);
COPY City FROM "${DATASET_DIR}/city.csv" (HEADER=true);
COPY Knows FROM "${DATASET_DIR}/knows.csv" (HEADER=true);
COPY LivesIn FROM "${DATASET_DIR}/lives_in.csv" (HEADER=true);
