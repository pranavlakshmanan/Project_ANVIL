# Agent Guidelines for Project ANVIL

## Build/Test Commands
- Check for `package.json`, `pyproject.toml`, `Cargo.toml`, or `Makefile` to identify project type
- Common patterns: `npm run build/test/lint`, `python -m pytest`, `cargo build/test`, `make build/test`
- For single tests: `npm test -- --testNamePattern="specific"`, `pytest path/to/test.py::test_name`
- Always run linting and type checking before committing

## Code Style Guidelines
- Follow existing patterns in the codebase - check neighboring files first
- Imports: Group standard library, third-party, then local imports with blank lines between
- Use existing libraries and frameworks already present in the project
- Maintain consistent naming conventions (camelCase vs snake_case vs kebab-case)
- Follow existing type annotation patterns and strictness levels
- Error handling: Use patterns established in the codebase (exceptions vs error returns)
- Never expose secrets, API keys, or sensitive data in code or logs

## Development Process
- Always verify libraries/frameworks are already used before introducing new dependencies
- Run tests after changes to ensure nothing breaks
- Check for existing test patterns and follow the same structure
- Look for .cursorrules, .github/copilot-instructions.md, or similar for project-specific rules