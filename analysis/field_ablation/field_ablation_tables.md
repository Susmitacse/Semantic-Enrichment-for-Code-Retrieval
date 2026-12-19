# Single-field-group retrieval ablation

## apps -- NDCG@10

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 11.52 | 83.64 | 14.74 | 49.57 | 23.44 | 1.05 |
| metadata_only | 19.76 | 76.79 | 24.89 | 52.20 | 30.37 | 14.52 |
| metadata_plus_code | 18.87 | 84.53 | 26.91 | 58.69 | 32.13 | 14.21 |
| field_what_it_does_only | 11.60 | 54.84 | 17.95 | 35.88 | 24.11 | 11.48 |
| field_input_output_only | 20.07 | 72.82 | 24.85 | 51.98 | 32.70 | 10.99 |
| field_query_variants_only | 8.53 | 23.32 | 7.99 | 11.03 | 4.56 | 3.85 |
| field_tags_only | 3.22 | 13.18 | 3.28 | 11.97 | 2.52 | 1.66 |
| field_what_it_does_plus_code | 15.70 | 84.54 | 22.58 | 57.41 | 31.51 | 11.80 |
| field_input_output_plus_code | 19.27 | 85.02 | 25.75 | 59.71 | 33.70 | 10.34 |
| field_query_variants_plus_code | 14.45 | 84.62 | 21.08 | 55.32 | 24.67 | 4.29 |
| field_tags_plus_code | 10.85 | 84.50 | 17.41 | 53.15 | 24.48 | 1.33 |

## apps -- Recall@100

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 34.34 | 98.54 | 42.90 | 86.11 | 56.68 | 4.75 |
| metadata_only | 50.12 | 97.61 | 58.30 | 86.24 | 64.91 | 41.41 |
| metadata_plus_code | 50.28 | 98.57 | 62.47 | 90.46 | 67.04 | 40.96 |
| field_what_it_does_only | 36.71 | 91.66 | 47.41 | 75.72 | 55.67 | 34.21 |
| field_input_output_only | 51.82 | 96.73 | 60.77 | 86.08 | 67.09 | 32.75 |
| field_query_variants_only | 32.09 | 68.42 | 27.60 | 42.44 | 25.36 | 12.70 |
| field_tags_only | 18.70 | 53.17 | 16.15 | 46.22 | 16.31 | 10.97 |
| field_what_it_does_plus_code | 45.66 | 98.70 | 57.18 | 90.04 | 66.08 | 35.25 |
| field_input_output_plus_code | 52.54 | 98.59 | 61.94 | 91.23 | 69.19 | 31.47 |
| field_query_variants_plus_code | 45.07 | 98.78 | 54.05 | 88.50 | 59.81 | 13.71 |
| field_tags_plus_code | 38.75 | 98.96 | 49.40 | 88.82 | 59.18 | 5.84 |

## apps -- Recall@1000

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 68.13 | 99.87 | 75.43 | 97.82 | 83.64 | 32.35 |
| metadata_only | 77.88 | 99.79 | 84.49 | 97.42 | 88.87 | 70.17 |
| metadata_plus_code | 81.19 | 99.87 | 89.00 | 98.38 | 90.52 | 71.16 |
| field_what_it_does_only | 71.29 | 99.10 | 78.03 | 95.62 | 84.67 | 63.40 |
| field_input_output_only | 79.92 | 99.81 | 87.04 | 97.64 | 89.19 | 62.02 |
| field_query_variants_only | 66.06 | 93.68 | 63.69 | 83.35 | 67.97 | 45.82 |
| field_tags_only | 58.06 | 89.14 | 54.05 | 82.12 | 57.24 | 34.71 |
| field_what_it_does_plus_code | 78.70 | 99.87 | 86.00 | 98.27 | 90.70 | 65.18 |
| field_input_output_plus_code | 82.07 | 99.87 | 88.92 | 98.78 | 91.63 | 62.66 |
| field_query_variants_plus_code | 78.30 | 99.89 | 83.96 | 97.85 | 88.63 | 47.81 |
| field_tags_plus_code | 73.81 | 99.89 | 81.19 | 98.19 | 86.75 | 41.33 |

## synthetic-text2sql -- NDCG@10

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 54.66 | 68.37 | 48.04 | 64.25 | 64.34 | 17.27 |
| metadata_only | 69.31 | 74.48 | 67.37 | 71.74 | 74.68 | 65.55 |
| metadata_plus_code | 69.90 | 74.86 | 67.05 | 72.83 | 74.10 | 66.17 |
| field_what_it_does_only | 63.33 | 73.72 | 61.79 | 70.70 | 74.68 | 59.12 |
| field_query_variants_only | 64.95 | 66.20 | 68.33 | 70.49 | 64.14 | 60.26 |
| field_database_elements_only | 24.68 | 27.73 | 19.09 | 28.37 | 27.48 | 7.99 |
| field_operation_tags_only | 21.15 | 16.43 | 25.94 | 36.49 | 19.80 | 13.77 |
| field_what_it_does_plus_code | 67.33 | 75.05 | 63.08 | 72.43 | 74.49 | 61.19 |
| field_query_variants_plus_code | 69.27 | 73.25 | 69.22 | 73.69 | 72.00 | 63.52 |
| field_database_elements_plus_code | 54.05 | 68.88 | 46.99 | 63.44 | 63.76 | 18.51 |
| field_operation_tags_plus_code | 54.89 | 72.51 | 53.00 | 68.85 | 67.44 | 24.92 |

## synthetic-text2sql -- Recall@100

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 97.09 | 99.93 | 94.67 | 99.40 | 99.35 | 53.39 |
| metadata_only | 98.07 | 99.76 | 96.38 | 98.96 | 99.67 | 97.15 |
| metadata_plus_code | 98.39 | 99.80 | 98.09 | 99.11 | 99.69 | 97.32 |
| field_what_it_does_only | 96.84 | 99.74 | 96.31 | 98.99 | 99.61 | 95.35 |
| field_query_variants_only | 97.42 | 98.99 | 98.17 | 99.08 | 98.94 | 95.01 |
| field_database_elements_only | 77.88 | 84.86 | 72.69 | 84.40 | 82.84 | 35.24 |
| field_operation_tags_only | 58.60 | 54.69 | 60.13 | 70.84 | 63.65 | 37.36 |
| field_what_it_does_plus_code | 98.14 | 99.90 | 97.20 | 99.18 | 99.64 | 96.00 |
| field_query_variants_plus_code | 98.55 | 99.73 | 98.29 | 99.44 | 99.59 | 96.91 |
| field_database_elements_plus_code | 96.26 | 99.78 | 93.73 | 99.04 | 99.27 | 56.08 |
| field_operation_tags_plus_code | 96.43 | 99.74 | 93.97 | 98.84 | 98.99 | 60.11 |

## synthetic-text2sql -- Recall@1000

| representation | e5-base | jina-0.5 | bge-m3 | sfr-code-400m | coderankembed | sparse |
|---|---|---|---|---|---|---|
| code_only | 99.76 | 99.98 | 99.42 | 99.97 | 99.98 | 78.69 |
| metadata_only | 99.80 | 100.00 | 97.28 | 99.88 | 99.97 | 99.62 |
| metadata_plus_code | 99.83 | 100.00 | 99.76 | 99.93 | 99.98 | 99.61 |
| field_what_it_does_only | 99.69 | 100.00 | 99.52 | 99.88 | 99.97 | 99.03 |
| field_query_variants_only | 99.61 | 99.86 | 99.85 | 99.86 | 99.86 | 98.91 |
| field_database_elements_only | 97.03 | 98.34 | 95.66 | 98.62 | 97.74 | 61.39 |
| field_operation_tags_only | 76.33 | 75.68 | 76.16 | 84.45 | 81.51 | 51.89 |
| field_what_it_does_plus_code | 99.83 | 100.00 | 99.67 | 99.90 | 99.98 | 99.18 |
| field_query_variants_plus_code | 99.83 | 99.97 | 99.86 | 100.00 | 99.98 | 99.50 |
| field_database_elements_plus_code | 99.66 | 100.00 | 99.21 | 99.97 | 99.98 | 78.77 |
| field_operation_tags_plus_code | 99.62 | 100.00 | 99.20 | 99.90 | 99.95 | 83.27 |
