# Significance vs. code-only baseline (all saved runs)

Paired t-test on shared query ids; Bonferroni-corrected within each setting (every method x metric row of that setting). Cells: method mean (delta vs. the setting's code-only baseline). Stars: * p<.05, ** p<.01, *** p<.001 (corrected); no star = not significant. A starred negative delta is a significant *drop*.

## Retrieval (baseline: code_only retrieval, same retriever)

### Retrieval -- apps

| setting | method | N | NDCG@10 | Recall@100 | Recall@1000 |
|---|---|---:|---:|---:|---:|
| e5-base | code_only *(baseline)* | 3765 | 0.1152 | 0.3434 | 0.6813 |
| e5-base | metadata_only | 3765 | 0.1976*** (+0.0824) | 0.5012*** (+0.1578) | 0.7788*** (+0.0975) |
| e5-base | metadata_only_with_tags | 3765 | 0.1946*** (+0.0793) | 0.4948*** (+0.1514) | 0.7756*** (+0.0943) |
| e5-base | metadata_plus_code | 3765 | 0.1887*** (+0.0735) | 0.5028*** (+0.1594) | 0.8119*** (+0.1307) |
| e5-base | metadata_plus_code_with_tags | 3765 | 0.1804*** (+0.0652) | 0.4903*** (+0.1469) | 0.8019*** (+0.1206) |
| e5-base | rrf_metadata_code | 3765 | 0.1920*** (+0.0768) | 0.5216*** (+0.1782) | 0.8210*** (+0.1397) |
| e5-base | rrf_metadata_tags_code | 3765 | 0.1910*** (+0.0758) | 0.5235*** (+0.1801) | 0.8175*** (+0.1363) |
| e5-base | field_input_output_only | 3765 | 0.2007*** (+0.0854) | 0.5182*** (+0.1748) | 0.7992*** (+0.1179) |
| e5-base | field_input_output_plus_code | 3765 | 0.1927*** (+0.0775) | 0.5254*** (+0.1819) | 0.8207*** (+0.1394) |
| e5-base | field_query_variants_only | 3765 | 0.0853*** (-0.0300) | 0.3209 (-0.0226) | 0.6606 (-0.0207) |
| e5-base | field_query_variants_plus_code | 3765 | 0.1444*** (+0.0292) | 0.4507*** (+0.1073) | 0.7830*** (+0.1017) |
| e5-base | field_tags_only | 3765 | 0.0322*** (-0.0831) | 0.1870*** (-0.1564) | 0.5806*** (-0.1007) |
| e5-base | field_tags_plus_code | 3765 | 0.1085 (-0.0067) | 0.3875*** (+0.0441) | 0.7381*** (+0.0568) |
| e5-base | field_what_it_does_only | 3765 | 0.1160 (+0.0007) | 0.3671 (+0.0236) | 0.7129* (+0.0316) |
| e5-base | field_what_it_does_plus_code | 3765 | 0.1570*** (+0.0417) | 0.4566*** (+0.1132) | 0.7870*** (+0.1057) |
| bge-m3 | code_only *(baseline)* | 3765 | 0.1474 | 0.4289 | 0.7543 |
| bge-m3 | metadata_only | 3765 | 0.2489*** (+0.1016) | 0.5830*** (+0.1540) | 0.8449*** (+0.0906) |
| bge-m3 | metadata_only_with_tags | 3765 | 0.2390*** (+0.0917) | 0.5737*** (+0.1447) | 0.8393*** (+0.0850) |
| bge-m3 | metadata_plus_code | 3765 | 0.2691*** (+0.1217) | 0.6247*** (+0.1958) | 0.8900*** (+0.1357) |
| bge-m3 | metadata_plus_code_with_tags | 3765 | 0.2612*** (+0.1139) | 0.6170*** (+0.1880) | 0.8884*** (+0.1341) |
| bge-m3 | rrf_metadata_code | 3765 | 0.2282*** (+0.0808) | 0.6260*** (+0.1971) | 0.8834*** (+0.1291) |
| bge-m3 | rrf_metadata_tags_code | 3765 | 0.2249*** (+0.0776) | 0.6186*** (+0.1896) | 0.8807*** (+0.1264) |
| bge-m3 | field_input_output_only | 3765 | 0.2485*** (+0.1011) | 0.6077*** (+0.1787) | 0.8704*** (+0.1161) |
| bge-m3 | field_input_output_plus_code | 3765 | 0.2575*** (+0.1101) | 0.6194*** (+0.1904) | 0.8892*** (+0.1349) |
| bge-m3 | field_query_variants_only | 3765 | 0.0799*** (-0.0675) | 0.2760*** (-0.1530) | 0.6369*** (-0.1174) |
| bge-m3 | field_query_variants_plus_code | 3765 | 0.2108*** (+0.0634) | 0.5405*** (+0.1115) | 0.8396*** (+0.0853) |
| bge-m3 | field_tags_only | 3765 | 0.0328*** (-0.1146) | 0.1615*** (-0.2675) | 0.5405*** (-0.2138) |
| bge-m3 | field_tags_plus_code | 3765 | 0.1741*** (+0.0267) | 0.4940*** (+0.0651) | 0.8119*** (+0.0576) |
| bge-m3 | field_what_it_does_only | 3765 | 0.1795*** (+0.0322) | 0.4741*** (+0.0452) | 0.7803 (+0.0260) |
| bge-m3 | field_what_it_does_plus_code | 3765 | 0.2258*** (+0.0785) | 0.5718*** (+0.1429) | 0.8600*** (+0.1057) |
| jina-code-0.5b | code_only *(baseline)* | 3765 | 0.8364 | 0.9854 | 0.9987 |
| jina-code-0.5b | metadata_only | 3765 | 0.7679*** (-0.0686) | 0.9761** (-0.0093) | 0.9979 (-0.0008) |
| jina-code-0.5b | metadata_only_with_tags | 3765 | 0.7653*** (-0.0712) | 0.9764** (-0.0090) | 0.9981 (-0.0005) |
| jina-code-0.5b | metadata_plus_code | 3765 | 0.8453 (+0.0089) | 0.9857 (+0.0003) | 0.9987 (+0.0000) |
| jina-code-0.5b | metadata_plus_code_with_tags | 3765 | 0.8466 (+0.0101) | 0.9849 (-0.0005) | 0.9987 (+0.0000) |
| jina-code-0.5b | rrf_metadata_code | 3765 | 0.8269 (-0.0096) | 0.9878 (+0.0024) | 0.9987 (+0.0000) |
| jina-code-0.5b | rrf_metadata_tags_code | 3765 | 0.8253* (-0.0112) | 0.9883 (+0.0029) | 0.9987 (+0.0000) |
| jina-code-0.5b | field_input_output_only | 3765 | 0.7282*** (-0.1083) | 0.9673*** (-0.0181) | 0.9981 (-0.0005) |
| jina-code-0.5b | field_input_output_plus_code | 3765 | 0.8502*** (+0.0137) | 0.9859 (+0.0005) | 0.9987 (+0.0000) |
| jina-code-0.5b | field_query_variants_only | 3765 | 0.2332*** (-0.6033) | 0.6842*** (-0.3012) | 0.9368*** (-0.0619) |
| jina-code-0.5b | field_query_variants_plus_code | 3765 | 0.8462** (+0.0097) | 0.9878 (+0.0024) | 0.9989 (+0.0003) |
| jina-code-0.5b | field_tags_only | 3765 | 0.1318*** (-0.7047) | 0.5317*** (-0.4536) | 0.8914*** (-0.1073) |
| jina-code-0.5b | field_tags_plus_code | 3765 | 0.8450*** (+0.0086) | 0.9896** (+0.0043) | 0.9989 (+0.0003) |
| jina-code-0.5b | field_what_it_does_only | 3765 | 0.5484*** (-0.2881) | 0.9166*** (-0.0688) | 0.9910*** (-0.0077) |
| jina-code-0.5b | field_what_it_does_plus_code | 3765 | 0.8454 (+0.0089) | 0.9870 (+0.0016) | 0.9987 (+0.0000) |
| bm25 | code_only *(baseline)* | 3765 | 0.0105 | 0.0475 | 0.3235 |
| bm25 | metadata_only | 3765 | 0.1452*** (+0.1347) | 0.4141*** (+0.3665) | 0.7017*** (+0.3782) |
| bm25 | metadata_only_with_tags | 3765 | 0.1461*** (+0.1356) | 0.4109*** (+0.3634) | 0.7025*** (+0.3790) |
| bm25 | metadata_plus_code | 3765 | 0.1421*** (+0.1317) | 0.4096*** (+0.3620) | 0.7116*** (+0.3881) |
| bm25 | metadata_plus_code_with_tags | 3765 | 0.1413*** (+0.1308) | 0.4090*** (+0.3615) | 0.7108*** (+0.3872) |
| bm25 | rrf_metadata_code | 3765 | 0.0958*** (+0.0853) | 0.3726*** (+0.3251) | 0.6837*** (+0.3602) |
| bm25 | rrf_metadata_tags_code | 3765 | 0.0948*** (+0.0843) | 0.3734*** (+0.3259) | 0.6839*** (+0.3604) |
| bm25 | field_input_output_only | 3765 | 0.1099*** (+0.0994) | 0.3275*** (+0.2799) | 0.6202*** (+0.2967) |
| bm25 | field_input_output_plus_code | 3765 | 0.1034*** (+0.0929) | 0.3147*** (+0.2672) | 0.6266*** (+0.3030) |
| bm25 | field_query_variants_only | 3765 | 0.0385*** (+0.0281) | 0.1270*** (+0.0794) | 0.4582*** (+0.1347) |
| bm25 | field_query_variants_plus_code | 3765 | 0.0429*** (+0.0324) | 0.1371*** (+0.0895) | 0.4781*** (+0.1546) |
| bm25 | field_tags_only | 3765 | 0.0166 (+0.0061) | 0.1097*** (+0.0621) | 0.3471 (+0.0236) |
| bm25 | field_tags_plus_code | 3765 | 0.0133 (+0.0029) | 0.0584*** (+0.0109) | 0.4133*** (+0.0898) |
| bm25 | field_what_it_does_only | 3765 | 0.1148*** (+0.1043) | 0.3421*** (+0.2946) | 0.6340*** (+0.3105) |
| bm25 | field_what_it_does_plus_code | 3765 | 0.1180*** (+0.1075) | 0.3525*** (+0.3049) | 0.6518*** (+0.3283) |
| sfr-code-400m | code_only *(baseline)* | 3765 | 0.4957 | 0.8611 | 0.9782 |
| sfr-code-400m | metadata_only | 3765 | 0.5220** (+0.0263) | 0.8624 (+0.0013) | 0.9742 (-0.0040) |
| sfr-code-400m | metadata_only_with_tags | 3765 | 0.5164* (+0.0207) | 0.8638 (+0.0027) | 0.9772 (-0.0011) |
| sfr-code-400m | metadata_plus_code | 3765 | 0.5869*** (+0.0912) | 0.9046*** (+0.0436) | 0.9838 (+0.0056) |
| sfr-code-400m | metadata_plus_code_with_tags | 3765 | 0.5825*** (+0.0868) | 0.8977*** (+0.0367) | 0.9849 (+0.0066) |
| sfr-code-400m | rrf_metadata_code | 3765 | 0.5585*** (+0.0629) | 0.9062*** (+0.0452) | 0.9872*** (+0.0090) |
| sfr-code-400m | rrf_metadata_tags_code | 3765 | 0.5568*** (+0.0612) | 0.9060*** (+0.0449) | 0.9867*** (+0.0085) |
| sfr-code-400m | field_input_output_only | 3765 | 0.5198* (+0.0242) | 0.8608 (-0.0003) | 0.9764 (-0.0019) |
| sfr-code-400m | field_input_output_plus_code | 3765 | 0.5971*** (+0.1015) | 0.9123*** (+0.0513) | 0.9878*** (+0.0096) |
| sfr-code-400m | field_query_variants_only | 3765 | 0.1103*** (-0.3854) | 0.4244*** (-0.4366) | 0.8335*** (-0.1447) |
| sfr-code-400m | field_query_variants_plus_code | 3765 | 0.5532*** (+0.0576) | 0.8850*** (+0.0239) | 0.9785 (+0.0003) |
| sfr-code-400m | field_tags_only | 3765 | 0.1197*** (-0.3760) | 0.4622*** (-0.3989) | 0.8213*** (-0.1570) |
| sfr-code-400m | field_tags_plus_code | 3765 | 0.5315*** (+0.0358) | 0.8882*** (+0.0271) | 0.9819 (+0.0037) |
| sfr-code-400m | field_what_it_does_only | 3765 | 0.3588*** (-0.1368) | 0.7572*** (-0.1038) | 0.9562*** (-0.0221) |
| sfr-code-400m | field_what_it_does_plus_code | 3765 | 0.5741*** (+0.0784) | 0.9004*** (+0.0393) | 0.9827 (+0.0045) |
| coderankembed | code_only *(baseline)* | 3765 | 0.2344 | 0.5668 | 0.8364 |
| coderankembed | metadata_only | 3765 | 0.3037*** (+0.0693) | 0.6491*** (+0.0823) | 0.8887*** (+0.0523) |
| coderankembed | metadata_only_with_tags | 3765 | 0.2929*** (+0.0585) | 0.6398*** (+0.0730) | 0.8863*** (+0.0499) |
| coderankembed | metadata_plus_code | 3765 | 0.3213*** (+0.0869) | 0.6704*** (+0.1036) | 0.9052*** (+0.0688) |
| coderankembed | metadata_plus_code_with_tags | 3765 | 0.3161*** (+0.0817) | 0.6672*** (+0.1004) | 0.9025*** (+0.0661) |
| coderankembed | rrf_metadata_code | 3765 | 0.3105*** (+0.0760) | 0.7033*** (+0.1365) | 0.9121*** (+0.0757) |
| coderankembed | rrf_metadata_tags_code | 3765 | 0.3066*** (+0.0722) | 0.6967*** (+0.1299) | 0.9102*** (+0.0738) |
| coderankembed | field_input_output_only | 3765 | 0.3270*** (+0.0925) | 0.6709*** (+0.1041) | 0.8919*** (+0.0555) |
| coderankembed | field_input_output_plus_code | 3765 | 0.3370*** (+0.1025) | 0.6919*** (+0.1251) | 0.9163*** (+0.0799) |
| coderankembed | field_query_variants_only | 3765 | 0.0456*** (-0.1888) | 0.2536*** (-0.3131) | 0.6797*** (-0.1567) |
| coderankembed | field_query_variants_plus_code | 3765 | 0.2467 (+0.0122) | 0.5981*** (+0.0313) | 0.8863*** (+0.0499) |
| coderankembed | field_tags_only | 3765 | 0.0252*** (-0.2092) | 0.1631*** (-0.4037) | 0.5724*** (-0.2640) |
| coderankembed | field_tags_plus_code | 3765 | 0.2448 (+0.0104) | 0.5918** (+0.0250) | 0.8675*** (+0.0311) |
| coderankembed | field_what_it_does_only | 3765 | 0.2411 (+0.0067) | 0.5567 (-0.0101) | 0.8468 (+0.0104) |
| coderankembed | field_what_it_does_plus_code | 3765 | 0.3151*** (+0.0807) | 0.6608*** (+0.0940) | 0.9070*** (+0.0707) |

### Retrieval -- synthetic-text2sql

| setting | method | N | NDCG@10 | Recall@100 | Recall@1000 |
|---|---|---:|---:|---:|---:|
| e5-base | code_only *(baseline)* | 5851 | 0.5466 | 0.9709 | 0.9976 |
| e5-base | metadata_only | 5851 | 0.6931*** (+0.1465) | 0.9807*** (+0.0097) | 0.9980 (+0.0003) |
| e5-base | metadata_only_with_tags | 5851 | 0.6929*** (+0.1464) | 0.9804*** (+0.0094) | 0.9980 (+0.0003) |
| e5-base | metadata_plus_code | 5851 | 0.6990*** (+0.1525) | 0.9839*** (+0.0130) | 0.9983 (+0.0007) |
| e5-base | metadata_plus_code_with_tags | 5851 | 0.6918*** (+0.1453) | 0.9834*** (+0.0125) | 0.9983 (+0.0007) |
| e5-base | rrf_metadata_code | 5851 | 0.6712*** (+0.1246) | 0.9843*** (+0.0133) | 0.9985 (+0.0008) |
| e5-base | rrf_metadata_tags_code | 5851 | 0.6714*** (+0.1248) | 0.9841*** (+0.0132) | 0.9983 (+0.0007) |
| e5-base | field_database_elements_only | 5851 | 0.2468*** (-0.2998) | 0.7788*** (-0.1921) | 0.9703*** (-0.0273) |
| e5-base | field_database_elements_plus_code | 5851 | 0.5405 (-0.0061) | 0.9626*** (-0.0084) | 0.9966 (-0.0010) |
| e5-base | field_operation_tags_only | 5851 | 0.2115*** (-0.3350) | 0.5860*** (-0.3849) | 0.7633*** (-0.2343) |
| e5-base | field_operation_tags_plus_code | 5851 | 0.5489 (+0.0024) | 0.9643 (-0.0067) | 0.9962 (-0.0014) |
| e5-base | field_query_variants_only | 5851 | 0.6495*** (+0.1029) | 0.9742 (+0.0032) | 0.9961 (-0.0015) |
| e5-base | field_query_variants_plus_code | 5851 | 0.6927*** (+0.1461) | 0.9855*** (+0.0145) | 0.9983 (+0.0007) |
| e5-base | field_what_it_does_only | 5851 | 0.6333*** (+0.0867) | 0.9684 (-0.0026) | 0.9969 (-0.0007) |
| e5-base | field_what_it_does_plus_code | 5851 | 0.6733*** (+0.1267) | 0.9814*** (+0.0104) | 0.9983 (+0.0007) |
| bge-m3 | code_only *(baseline)* | 5851 | 0.4804 | 0.9467 | 0.9942 |
| bge-m3 | metadata_only | 5851 | 0.6737*** (+0.1933) | 0.9638*** (+0.0171) | 0.9728*** (-0.0214) |
| bge-m3 | metadata_only_with_tags | 5851 | 0.6711*** (+0.1907) | 0.9624*** (+0.0157) | 0.9703*** (-0.0239) |
| bge-m3 | metadata_plus_code | 5851 | 0.6705*** (+0.1901) | 0.9809*** (+0.0342) | 0.9976* (+0.0034) |
| bge-m3 | metadata_plus_code_with_tags | 5851 | 0.6626*** (+0.1822) | 0.9793*** (+0.0326) | 0.9973 (+0.0031) |
| bge-m3 | rrf_metadata_code | 5851 | 0.6373*** (+0.1569) | 0.9764*** (+0.0297) | 0.9927 (-0.0015) |
| bge-m3 | rrf_metadata_tags_code | 5851 | 0.6364*** (+0.1560) | 0.9749*** (+0.0282) | 0.9925 (-0.0017) |
| bge-m3 | field_database_elements_only | 5851 | 0.1909*** (-0.2895) | 0.7269*** (-0.2198) | 0.9566*** (-0.0376) |
| bge-m3 | field_database_elements_plus_code | 5851 | 0.4699* (-0.0105) | 0.9373* (-0.0094) | 0.9921 (-0.0021) |
| bge-m3 | field_operation_tags_only | 5851 | 0.2594*** (-0.2210) | 0.6013*** (-0.3454) | 0.7616*** (-0.2326) |
| bge-m3 | field_operation_tags_plus_code | 5851 | 0.5300*** (+0.0497) | 0.9397 (-0.0070) | 0.9920 (-0.0022) |
| bge-m3 | field_query_variants_only | 5851 | 0.6833*** (+0.2029) | 0.9817*** (+0.0350) | 0.9985** (+0.0043) |
| bge-m3 | field_query_variants_plus_code | 5851 | 0.6922*** (+0.2118) | 0.9829*** (+0.0362) | 0.9986*** (+0.0044) |
| bge-m3 | field_what_it_does_only | 5851 | 0.6179*** (+0.1375) | 0.9631*** (+0.0164) | 0.9952 (+0.0010) |
| bge-m3 | field_what_it_does_plus_code | 5851 | 0.6308*** (+0.1505) | 0.9720*** (+0.0253) | 0.9968 (+0.0026) |
| jina-code-0.5b | code_only *(baseline)* | 5851 | 0.6837 | 0.9993 | 0.9998 |
| jina-code-0.5b | metadata_only | 5851 | 0.7448*** (+0.0611) | 0.9976 (-0.0017) | 1.0000 (+0.0002) |
| jina-code-0.5b | metadata_only_with_tags | 5851 | 0.7415*** (+0.0578) | 0.9971* (-0.0022) | 1.0000 (+0.0002) |
| jina-code-0.5b | metadata_plus_code | 5851 | 0.7486*** (+0.0649) | 0.9980 (-0.0014) | 1.0000 (+0.0002) |
| jina-code-0.5b | metadata_plus_code_with_tags | 5851 | 0.7490*** (+0.0653) | 0.9981 (-0.0012) | 1.0000 (+0.0002) |
| jina-code-0.5b | rrf_metadata_code | 5851 | 0.7269*** (+0.0432) | 0.9993 (+0.0000) | 1.0000 (+0.0002) |
| jina-code-0.5b | rrf_metadata_tags_code | 5851 | 0.7258*** (+0.0421) | 0.9993 (+0.0000) | 1.0000 (+0.0002) |
| jina-code-0.5b | field_database_elements_only | 5851 | 0.2772*** (-0.4064) | 0.8486*** (-0.1507) | 0.9834*** (-0.0164) |
| jina-code-0.5b | field_database_elements_plus_code | 5851 | 0.6887 (+0.0051) | 0.9978 (-0.0015) | 1.0000 (+0.0002) |
| jina-code-0.5b | field_operation_tags_only | 5851 | 0.1643*** (-0.5194) | 0.5469*** (-0.4524) | 0.7568*** (-0.2430) |
| jina-code-0.5b | field_operation_tags_plus_code | 5851 | 0.7251*** (+0.0414) | 0.9974* (-0.0019) | 1.0000 (+0.0002) |
| jina-code-0.5b | field_query_variants_only | 5851 | 0.6620*** (-0.0217) | 0.9899*** (-0.0094) | 0.9986 (-0.0012) |
| jina-code-0.5b | field_query_variants_plus_code | 5851 | 0.7325*** (+0.0488) | 0.9973 (-0.0021) | 0.9997 (-0.0002) |
| jina-code-0.5b | field_what_it_does_only | 5851 | 0.7372*** (+0.0535) | 0.9974 (-0.0019) | 1.0000 (+0.0002) |
| jina-code-0.5b | field_what_it_does_plus_code | 5851 | 0.7505*** (+0.0668) | 0.9990 (-0.0003) | 1.0000 (+0.0002) |
| bm25 | code_only *(baseline)* | 5851 | 0.1727 | 0.5339 | 0.7869 |
| bm25 | metadata_only | 5851 | 0.6555*** (+0.4827) | 0.9715*** (+0.4375) | 0.9962*** (+0.2094) |
| bm25 | metadata_only_with_tags | 5851 | 0.6585*** (+0.4857) | 0.9713*** (+0.4374) | 0.9964*** (+0.2095) |
| bm25 | metadata_plus_code | 5851 | 0.6617*** (+0.4890) | 0.9732*** (+0.4392) | 0.9961*** (+0.2092) |
| bm25 | metadata_plus_code_with_tags | 5851 | 0.6618*** (+0.4891) | 0.9725*** (+0.4386) | 0.9962*** (+0.2094) |
| bm25 | rrf_metadata_code | 5851 | 0.4121*** (+0.2394) | 0.9602*** (+0.4263) | 0.9949*** (+0.2080) |
| bm25 | rrf_metadata_tags_code | 5851 | 0.4097*** (+0.2369) | 0.9610*** (+0.4271) | 0.9950*** (+0.2082) |
| bm25 | field_database_elements_only | 5851 | 0.0799*** (-0.0929) | 0.3524*** (-0.1815) | 0.6139*** (-0.1730) |
| bm25 | field_database_elements_plus_code | 5851 | 0.1851*** (+0.0123) | 0.5608*** (+0.0268) | 0.7877 (+0.0008) |
| bm25 | field_operation_tags_only | 5851 | 0.1377*** (-0.0350) | 0.3736*** (-0.1603) | 0.5189*** (-0.2680) |
| bm25 | field_operation_tags_plus_code | 5851 | 0.2492*** (+0.0765) | 0.6011*** (+0.0672) | 0.8327*** (+0.0458) |
| bm25 | field_query_variants_only | 5851 | 0.6026*** (+0.4298) | 0.9501*** (+0.4162) | 0.9891*** (+0.2022) |
| bm25 | field_query_variants_plus_code | 5851 | 0.6352*** (+0.4624) | 0.9691*** (+0.4351) | 0.9950*** (+0.2082) |
| bm25 | field_what_it_does_only | 5851 | 0.5912*** (+0.4185) | 0.9535*** (+0.4196) | 0.9903*** (+0.2034) |
| bm25 | field_what_it_does_plus_code | 5851 | 0.6119*** (+0.4392) | 0.9600*** (+0.4261) | 0.9918*** (+0.2049) |
| sfr-code-400m | code_only *(baseline)* | 5851 | 0.6425 | 0.9940 | 0.9997 |
| sfr-code-400m | metadata_only | 5851 | 0.7174*** (+0.0749) | 0.9896** (-0.0044) | 0.9988 (-0.0008) |
| sfr-code-400m | metadata_only_with_tags | 5851 | 0.7192*** (+0.0767) | 0.9903* (-0.0038) | 0.9986 (-0.0010) |
| sfr-code-400m | metadata_plus_code | 5851 | 0.7283*** (+0.0858) | 0.9911 (-0.0029) | 0.9993 (-0.0003) |
| sfr-code-400m | metadata_plus_code_with_tags | 5851 | 0.7286*** (+0.0862) | 0.9915 (-0.0026) | 0.9990 (-0.0007) |
| sfr-code-400m | rrf_metadata_code | 5851 | 0.7098*** (+0.0673) | 0.9945 (+0.0005) | 0.9997 (+0.0000) |
| sfr-code-400m | rrf_metadata_tags_code | 5851 | 0.7126*** (+0.0701) | 0.9950 (+0.0010) | 0.9997 (+0.0000) |
| sfr-code-400m | field_database_elements_only | 5851 | 0.2837*** (-0.3588) | 0.8440*** (-0.1501) | 0.9862*** (-0.0135) |
| sfr-code-400m | field_database_elements_plus_code | 5851 | 0.6344 (-0.0081) | 0.9904* (-0.0036) | 0.9997 (+0.0000) |
| sfr-code-400m | field_operation_tags_only | 5851 | 0.3649*** (-0.2776) | 0.7084*** (-0.2856) | 0.8445*** (-0.1552) |
| sfr-code-400m | field_operation_tags_plus_code | 5851 | 0.6885*** (+0.0460) | 0.9884*** (-0.0056) | 0.9990 (-0.0007) |
| sfr-code-400m | field_query_variants_only | 5851 | 0.7049*** (+0.0624) | 0.9908 (-0.0032) | 0.9986 (-0.0010) |
| sfr-code-400m | field_query_variants_plus_code | 5851 | 0.7369*** (+0.0944) | 0.9944 (+0.0003) | 1.0000 (+0.0003) |
| sfr-code-400m | field_what_it_does_only | 5851 | 0.7070*** (+0.0645) | 0.9899* (-0.0041) | 0.9988 (-0.0008) |
| sfr-code-400m | field_what_it_does_plus_code | 5851 | 0.7243*** (+0.0818) | 0.9918 (-0.0022) | 0.9990 (-0.0007) |
| coderankembed | code_only *(baseline)* | 5851 | 0.6434 | 0.9935 | 0.9998 |
| coderankembed | metadata_only | 5851 | 0.7468*** (+0.1033) | 0.9968* (+0.0032) | 0.9997 (-0.0002) |
| coderankembed | metadata_only_with_tags | 5851 | 0.7470*** (+0.1036) | 0.9966* (+0.0031) | 0.9997 (-0.0002) |
| coderankembed | metadata_plus_code | 5851 | 0.7410*** (+0.0976) | 0.9969* (+0.0034) | 0.9998 (+0.0000) |
| coderankembed | metadata_plus_code_with_tags | 5851 | 0.7414*** (+0.0980) | 0.9964 (+0.0029) | 0.9998 (+0.0000) |
| coderankembed | rrf_metadata_code | 5851 | 0.7254*** (+0.0820) | 0.9969*** (+0.0034) | 0.9998 (+0.0000) |
| coderankembed | rrf_metadata_tags_code | 5851 | 0.7265*** (+0.0831) | 0.9966** (+0.0031) | 0.9998 (+0.0000) |
| coderankembed | field_database_elements_only | 5851 | 0.2748*** (-0.3686) | 0.8284*** (-0.1651) | 0.9774*** (-0.0224) |
| coderankembed | field_database_elements_plus_code | 5851 | 0.6376 (-0.0058) | 0.9927 (-0.0008) | 0.9998 (+0.0000) |
| coderankembed | field_operation_tags_only | 5851 | 0.1980*** (-0.4454) | 0.6365*** (-0.3570) | 0.8151*** (-0.1847) |
| coderankembed | field_operation_tags_plus_code | 5851 | 0.6744*** (+0.0309) | 0.9899* (-0.0036) | 0.9995 (-0.0003) |
| coderankembed | field_query_variants_only | 5851 | 0.6414 (-0.0020) | 0.9894 (-0.0041) | 0.9986 (-0.0012) |
| coderankembed | field_query_variants_plus_code | 5851 | 0.7200*** (+0.0765) | 0.9959 (+0.0024) | 0.9998 (+0.0000) |
| coderankembed | field_what_it_does_only | 5851 | 0.7468*** (+0.1033) | 0.9961 (+0.0026) | 0.9997 (-0.0002) |
| coderankembed | field_what_it_does_plus_code | 5851 | 0.7449*** (+0.1015) | 0.9964 (+0.0029) | 0.9998 (+0.0000) |
| rrf dense+sparse | code_only *(baseline)* | 5851 | 0.4513 | 0.9487 | 0.9942 |
| rrf dense+sparse | metadata_only | 5851 | 0.4438 (-0.0075) | 0.9670*** (+0.0183) | 0.9956 (+0.0014) |
| rrf dense+sparse | metadata_only_with_tags | 5851 | 0.4453 (-0.0060) | 0.9687*** (+0.0200) | 0.9964 (+0.0022) |
| rrf dense+sparse | metadata_plus_code | 5851 | 0.4490 (-0.0023) | 0.9732*** (+0.0244) | 0.9969* (+0.0027) |
| rrf dense+sparse | metadata_plus_code_with_tags | 5851 | 0.4443 (-0.0070) | 0.9720*** (+0.0232) | 0.9971* (+0.0029) |

## Reranking (baseline: code-only reranking of the same run family)

### Reranking -- apps

| setting | method | N | NDCG@10 | NDCG@1 |
|---|---|---:|---:|---:|
| RERANK final / e5-base | retr:code + rerank:code *(baseline)* | 3765 | 0.3252 | 0.3052 |
| RERANK final / e5-base | retr:metadata_code + rerank:code | 3765 | 0.4647*** (+0.1394) | 0.4239*** (+0.1187) |
| RERANK final / e5-base | retr:metadata_tags_code + rerank:code | 3765 | 0.4562*** (+0.1310) | 0.4194*** (+0.1142) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata | 3765 | 0.4573*** (+0.1321) | 0.4207*** (+0.1155) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.4639*** (+0.1387) | 0.4284*** (+0.1232) |
| RERANK final / bge-m3 | retr:code + rerank:code *(baseline)* | 3765 | 0.3999 | 0.3716 |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code | 3765 | 0.5662*** (+0.1663) | 0.5102*** (+0.1386) |
| RERANK final / bge-m3 | retr:metadata_tags_code + rerank:code | 3765 | 0.5581*** (+0.1582) | 0.5020*** (+0.1304) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata | 3765 | 0.5487*** (+0.1489) | 0.4967*** (+0.1251) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.5579*** (+0.1580) | 0.5047*** (+0.1331) |
| RERANK final / jina-code-0.5b | retr:code + rerank:code *(baseline)* | 3765 | 0.7880 | 0.6595 |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code | 3765 | 0.7860 (-0.0020) | 0.6582 (-0.0013) |
| RERANK final / jina-code-0.5b | retr:metadata_tags_code + rerank:code | 3765 | 0.7871 (-0.0009) | 0.6595 (+0.0000) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata | 3765 | 0.7493*** (-0.0387) | 0.6311*** (-0.0284) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.7693*** (-0.0186) | 0.6483 (-0.0112) |
| RERANK final / bm25 | retr:code + rerank:code *(baseline)* | 3765 | 0.0463 | 0.0452 |
| RERANK final / bm25 | retr:metadata_code + rerank:code | 3765 | 0.3821*** (+0.3358) | 0.3519*** (+0.3068) |
| RERANK final / bm25 | retr:metadata_tags_code + rerank:code | 3765 | 0.3818*** (+0.3355) | 0.3514*** (+0.3062) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata | 3765 | 0.3745*** (+0.3282) | 0.3469*** (+0.3017) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata_tags | 3765 | 0.3798*** (+0.3335) | 0.3546*** (+0.3094) |
| pointwise IDA (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.3143 | 0.2839 |
| pointwise IDA (dense e5) | rerank:metadata_only | 3765 | 0.0224*** (-0.2919) | 0.0045*** (-0.2794) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code | 3765 | 0.4166*** (+0.1023) | 0.3673*** (+0.0834) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code + tags | 3765 | 0.4333*** (+0.1190) | 0.4011*** (+0.1171) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code (dense/ rerun) | 3765 | 0.0019*** (-0.3124) | 0.0011*** (-0.2829) |
| pointwise top3 b8 (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.0013 | 0.0005 |
| pointwise top3 b8 (dense e5) | rerank:metadata_only | 3765 | 0.0274*** (+0.0261) | 0.0032* (+0.0027) |
| pointwise top3 b8 (dense e5) | rerank:metadata_plus_code | 3765 | 0.0017 (+0.0004) | 0.0011 (+0.0005) |
| pointwise local HF tok8192 | rerank:code_only *(baseline)* | 3765 | 0.3145 | 0.2845 |
| pointwise local HF tok8192 | rerank:metadata_only | 3765 | 0.0212*** (-0.2933) | 0.0003*** (-0.2842) |
| pointwise local HF tok8192 | rerank:metadata_plus_code | 3765 | 0.4173*** (+0.1028) | 0.3681*** (+0.0837) |
| listwise (dense e5) | rerank:code_only *(baseline)* | 3765 | 0.1409 | 0.1230 |
| listwise (dense e5) | rerank:metadata_only | 3765 | 0.1389 (-0.0020) | 0.0717*** (-0.0513) |
| listwise (dense e5) | rerank:metadata_plus_code | 3765 | 0.2257*** (+0.0849) | 0.2149*** (+0.0919) |
| final / dense e5 (ida b8) | rerank:code *(baseline)* | 3765 | 0.3262 | 0.3057 |
| final / dense e5 (ida b8) | rerank:metadata_plus_code | 3765 | 0.4615*** (+0.1353) | 0.4231*** (+0.1174) |
| final / dense e5 (ida b8) | rrf retr + rerank:metadata_code | 3765 | 0.4788*** (+0.1525) | 0.4382*** (+0.1325) |
| final / sparse (tok32768 b300) | rerank:code_only *(baseline)* | 3765 | 0.0469 | 0.0459 |
| final / sparse (tok32768 b300) | rerank:metadata_plus_code | 3765 | 0.3808*** (+0.3339) | 0.3543*** (+0.3084) |

### Reranking -- synthetic-text2sql

| setting | method | N | NDCG@10 | NDCG@1 |
|---|---|---:|---:|---:|
| RERANK final / e5-base | retr:code + rerank:code *(baseline)* | 5851 | 0.6538 | 0.2068 |
| RERANK final / e5-base | retr:metadata_code + rerank:code | 5851 | 0.6651*** (+0.0113) | 0.2283** (+0.0215) |
| RERANK final / e5-base | retr:metadata_tags_code + rerank:code | 5851 | 0.6611 (+0.0073) | 0.2152 (+0.0084) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata | 5851 | 0.7492*** (+0.0954) | 0.4374*** (+0.2306) |
| RERANK final / e5-base | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7535*** (+0.0998) | 0.4514*** (+0.2446) |
| RERANK final / bge-m3 | retr:code + rerank:code *(baseline)* | 5851 | 0.6473 | 0.2193 |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code | 5851 | 0.6501 (+0.0029) | 0.1928*** (-0.0265) |
| RERANK final / bge-m3 | retr:metadata_tags_code + rerank:code | 5851 | 0.6653*** (+0.0180) | 0.2328 (+0.0135) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata | 5851 | 0.7481*** (+0.1008) | 0.4379*** (+0.2186) |
| RERANK final / bge-m3 | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7517*** (+0.1044) | 0.4497*** (+0.2304) |
| RERANK final / jina-code-0.5b | retr:code + rerank:code *(baseline)* | 5851 | 0.6531 | 0.1936 |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code | 5851 | 0.6624** (+0.0093) | 0.2198*** (+0.0261) |
| RERANK final / jina-code-0.5b | retr:metadata_tags_code + rerank:code | 5851 | 0.6663*** (+0.0132) | 0.2287*** (+0.0350) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata | 5851 | 0.7488*** (+0.0957) | 0.4310*** (+0.2374) |
| RERANK final / jina-code-0.5b | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7554*** (+0.1023) | 0.4516*** (+0.2579) |
| RERANK final / bm25 | retr:code + rerank:code *(baseline)* | 5851 | 0.3840 | 0.1453 |
| RERANK final / bm25 | retr:metadata_code + rerank:code | 5851 | 0.6704*** (+0.2863) | 0.2471*** (+0.1019) |
| RERANK final / bm25 | retr:metadata_tags_code + rerank:code | 5851 | 0.6501*** (+0.2661) | 0.1957*** (+0.0504) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata | 5851 | 0.7457*** (+0.3617) | 0.4355*** (+0.2902) |
| RERANK final / bm25 | retr:metadata_code + rerank:code_metadata_tags | 5851 | 0.7500*** (+0.3660) | 0.4505*** (+0.3053) |
| pointwise IDA (dense e5) | rerank:code_only *(baseline)* | 5851 | 0.6544 | 0.1972 |
| pointwise IDA (dense e5) | rerank:metadata_only | 5851 | 0.0054*** (-0.6490) | 0.0012*** (-0.1960) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code | 5851 | 0.6646** (+0.0103) | 0.2090 (+0.0118) |
| pointwise IDA (dense e5) | rerank:metadata_plus_code + tags | 5851 | 0.7533*** (+0.0989) | 0.4495*** (+0.2523) |
| final / sparse (tok32768 b300) | rerank:code_only *(baseline)* | 5851 | 0.3850 | 0.1501 |
| final / sparse (tok32768 b300) | rerank:metadata_plus_code | 5851 | 0.7482*** (+0.3632) | 0.4459*** (+0.2959) |
| final / dense (tok32768 b300) | rerank:code_only *(baseline)* | 5851 | 0.6494 | 0.2131 |
| final / dense (tok32768 b300) | rerank:metadata_plus_code | 5851 | 0.7524*** (+0.1030) | 0.4468*** (+0.2336) |
| final / dense (tok32768 b300) | rrf_dense retr + rerank:metadata_plus_code | 5851 | 0.7560*** (+0.1066) | 0.4543*** (+0.2412) |
