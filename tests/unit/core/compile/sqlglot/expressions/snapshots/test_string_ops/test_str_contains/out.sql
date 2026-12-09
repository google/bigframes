SELECT
  INSTR(`string_col`, 'e') > 0 AS `literal`,
  INSTR(`string_col`, '50%') > 0 AS `percent`,
  INSTR(`string_col`, 'a_b') > 0 AS `underscore`,
  INSTR(`string_col`, 'a\\b') > 0 AS `backslash`,
  INSTR(`string_col`, 'a\\') > 0 AS `trailing_backslash`,
  INSTR(`string_col`, '\\%') > 0 AS `escaped_percent`,
  INSTR(`string_col`, '') > 0 AS `empty`
FROM `bigframes-dev`.`sqlglot_test`.`scalar_types` AS `bft_0`