# Nucleus Development Guidelines

1. Follow `.gitattributes` for line endings. Repository text files use LF by
   default; preserve explicit exceptions such as `.bat` and `.cmd` files. Use
   UTF-8 without BOM and tabs for indentation. Do not alter the encoding,
   indentation, or line endings of untouched lines.

2. Keep API and CUDA behavior consistent with adjacent code. Reuse existing
   Nucleus types, `NS_*` macros, logging, and error-handling patterns instead of
   creating parallel helpers or changing error semantics without a clear need.

3. Match the established style of nearby code in the same module before editing.
   Preserve its naming, include ordering, file layout, comments, control flow,
   brace and spacing conventions, and local helper usage. Keep changes narrowly
   scoped: avoid unrelated reformatting, renaming, or refactoring. When adding
   tests, follow the structure, naming, and fixture patterns of nearby tests.

4. Do not add function input validation to code you write.

## Naming Conventions

- Use `PascalCase` for classes, structs, enums, public resource types and
  template parameters.
- Use `snake_case` for functions, variables and data members. Append a trailing
  underscore to private data members.
- Use `snake_case` for type traits, concepts and other metaprogramming utilities,
  including traits implemented as structs, such as `format_of`.
- Use the `_t` suffix for aliases that extract a type and the `_v` suffix for
  variable templates that expose a trait's value, as in `scalar_type_t` and
  `format_of_v`.
- Use `UPPER_SNAKE_CASE` for macros.

## Namespaces

- Place public APIs, resource types and general-purpose utilities in `ns`.
- Place public device-side types and interfaces in `ns::dev`.
- Place internal helpers for both host and device code in `ns::detail`.
