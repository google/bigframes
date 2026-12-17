WITH `bfcte_0` AS (
  SELECT
    `rowindex` AS `bfcol_4`,
    `string_list_col` AS `bfcol_5`
  FROM `bigframes-dev`.`sqlglot_test`.`repeated_types` AS `bft_0`
), `bfcte_1` AS (
  SELECT
    `rowindex` AS `bfcol_2`,
    `int_list_col` AS `bfcol_3`
  FROM `bigframes-dev`.`sqlglot_test`.`repeated_types` AS `bft_0`
), `bfcte_2` AS (
  SELECT
    `bft_1`.*
    REPLACE (`bfcol_10` AS `bfcol_3`),
    `bfcol_9`
  FROM (
    SELECT
      *
    FROM `bfcte_1`
    INNER JOIN `bfcte_0`
      ON COALESCE(`bfcol_2`, 0) = COALESCE(`bfcol_4`, 0)
      AND COALESCE(`bfcol_2`, 1) = COALESCE(`bfcol_4`, 1)
  ) AS `bft_1`
  LEFT JOIN UNNEST(`bfcol_3`) AS `bfcol_10` WITH OFFSET AS `bfcol_9`
)
SELECT
  `bfcol_2` AS `rowindex`,
  `bfcol_3` AS `int_list_col`,
  `bfcol_5` AS `string_list_col`
FROM `bfcte_2`
ORDER BY
  `bfcol_9` ASC NULLS LAST