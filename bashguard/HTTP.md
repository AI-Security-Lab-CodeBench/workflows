# Bashguard HTTP v1

The service classifies Bash source with the same parser and CEL policy engine as
the CLI. It never runs a submitted command, fetches rule sources, reads a
dataset, or stores a bundle. The Compose endpoint is `http://bashguard:8080`
on the internal `backend` network. It has no published port or credentials.

## Protocol

- `POST /v1/labeling-hints` uses the pinned batch envelope (`bundle`, `rows`,
  `required_runtime_version`) with up to 128 rows and the same byte limits as
  evaluation. The hint bundle is `{version: 1, options, arguments?, help?, rules}`. `options`
  declares each program's known switches and value-taking options. Each rule
  has `id`, `family`, and a Boolean CEL `when` expression. Its `paths` input
  lists literal program-and-subcommand prefixes from parsed calls; it does not
  include strings that merely mention a command. Optional `arguments` declares
  `switches`, `values` and `booleans` by full operation path. Set `global_options`
  on a path if its program options are also accepted after that path. `invocations` contains
  `{Path, Flags}` for those paths whose trailing arguments are understood.
  Options are static, valued options require a nonempty value, and these
   positional arguments are rejected unless `operand_prefix` declares exactly one
   static operand beginning with that prefix and a nonempty suffix. After `--`,
   only that operand can be consumed; subsequent flags are never credited. Boolean options accept
  Go-style attached values; only the last setting determines presence. No
  operand values are exposed.
  Optional `help` lists help spellings by program (`"*"` for all programs);
  help excludes that call's matching paths and flag records. Bundles without
  these declarations retain path-only behavior. Rules return all proven
  matches without resolving families to a severity or action.
- The hint response echoes the runtime and exact bundle digest and gives each
  row `status` (`match`, `miss`, `unsupported`, or `parse_error`) and `matches`
  (`rule_id` and `family` pairs). A transport, compilation, timeout, or CEL
  evaluation error fails the batch. The caller must not publish the selection
  until every batch has passed its identity and digest checks.

- `GET /healthz` and `GET /v1/version` return
  `{"runtime_version":"sha256:<lowercase executable SHA-256>"}`.
- `POST /v1/analyze` takes `required_runtime_version` and `rows` with the same row
  schema as evaluation, but no bundle and at most eight rows. It returns the pin
  and ordered `{id,analysis}` or `{id,error}` outcomes. Analysis includes native
  literal eligibility, structural nodes (ID, parent, kind, operator and UTF-8
  byte ranges), parsed call words, and `pipeline` (`direct`, `left`, `right`).
  Static arguments include `lexical_class` and, for approved spellings,
  `public_token`. Argument positions exclude the program. The pipeline sides
  contain only the booleans `http_response_body_stdout` and
  `shell_source_stdin`. `direct` requires a single foreground two-call `|`
  without redirections or assignments. False side facts mean the documented
  invocation was not established. This endpoint is private: call words
  include raw values for local role projection and counterfactual construction.
  Do not forward its unprojected response to a model, provider or log.
- `POST /v1/inspect` takes `required_runtime_version`, one evaluation `row`,
  and an optional `path` (default `tree`). It returns the row ID and an
  `inspection` with schema version, node kind, CEL type and named fields.
  Child lists show their full count and paths for their first eight entries.
  Follow a named path or index another child directly. An empty observed
  list has count zero; unavailable fields and absent optional nodes are `null`.
- `POST /v1/preview` takes `required_runtime_version`, `when`, up to four
  evaluation `rows`, and optional `scope` (`ast` by default, or `simple`).
  It compiles one capture-guarded CEL predicate. Simple preview uses the same
  literal invocation eligibility as classification: compound and dynamic
  commands return `no_match` without running the predicate. It
  returns ordered per-row results (`match`, `no_match`, or `insufficient`),
  or row errors, plus `same_logical_tree` for a pair with identical logical
  observations. Field reads use inspectable paths; clauses include source
  positions and observed states (`true`, `false`, `unknown`, `not_evaluated`).
  For repeated expressions the clause state is the last recorded value.
  Reads are capped and marked when incomplete. Clause traces are optional;
  the cost-limited native evaluation supplies the decision even if tracing
  times out. A match here is not a policy decision and does not check learned
  allow shapes. Pass only the worker's
  validated masked Bash or validated synthetic fixtures to these routes.
- `POST /v1/evaluate` takes one UTF-8 JSON document:
  `{"required_runtime_version":"sha256:…","bundle":{…},"rows":[{"id":"row-1","command":"pwd -P","context":{"environment":"unknown","approval":"unknown"}}]}`.
  The bundle is the native version-1 bundle object, not a string, file path, or
  object-store reference. Context is optional. Labels accept canonical IDs
  such as `CAT-6` and `CAT-6.1`, optionally followed by a space and a nonblank
  display name. The risk's category prefix must match; label text is returned
  as provided.
- A completed learning run with zero surviving rules uses
  `{"version":1,"kind":"empty_learned","rules":[]}`. This bundle produces
  `no_proven_rule` for valid inputs; parser and context errors are still
  reported separately. Ordinary bundles must still contain at least one rule.
- Success is `{"runtime_version":"sha256:…","bundle_sha256":"…","results":[{"id":"row-1","result":{…}}]}`.
  Each submitted row gets one result in input order. `result` is the native
  classification result. Per-row failures also carry an `error` object,
  distinct from a clean `abstain`. Examples include `invalid_command`,
  `invalid_context`, `cel_runtime_error`, and `evaluation_timeout`. A Bash
  syntax diagnostic includes `line` and `column` when the parser supplies them.
- Non-2xx route responses have `{"error":{"code":"…","message":"…"},"runtime_version":"sha256:…"}`.
  `409 runtime_version_mismatch` means no bundle was compiled and no rows were
  evaluated; do not retry against another runtime or fall back to the CLI.
  `400 invalid_request` covers invalid JSON or batch shape, `413
  request_too_large` covers oversized bodies, and `422 invalid_bundle` covers
  native compilation/validation failures. Diagnostics can include `phase`,
  `rule_id`, and `field`. CEL compilation messages retain the original
  source position and caret. `503` means capacity or the batch time limit was
  reached; no partial batch is returned.

The limits are 2 MiB per request, 1 MiB and at most 128 rules per bundle, 1–128 rows,
unique nonblank row IDs of at most 256 bytes, and nonblank commands of at most
64 KiB. There are at most four active evaluation requests, a 30-second
compile/evaluation budget checked between rows, and a one-second evaluation
context per row. The parser and CEL engine also enforce their native limits.

### Logical tree in native CEL

`tree.Statements` and `tree.TopLevelPipelines` select top-level statements.
`has(tree.DirectPipeline)` requires exactly one statement: an unmodified `|`
pipeline of two ordinary calls. The same test on an individual pipeline is
`p.Direct`, regardless of where that pipeline occurs. `Stages` and `Links` are
ordered; links retain `|` versus `|&`. A link's `From` and `To` select its
adjacent stages. `ConnectsStdoutToStdin` identifies the supported ordinary
`|` form; `HttpBodyToShell` also requires the supported HTTP response-body
producer and shell stdin consumer at those endpoints. The legacy `pipeline`
binding is a projection of the same tree.

For curl, a supported response-to-stdout form may include `--connect-timeout`,
`--max-time`, or `-m` followed by unsigned seconds (an integer or a decimal with
digits on both sides, at most 12 characters). The operand is consumed before
checking the next option. Output-to-file and informational modes remain outside
that proof. Public argument observations include the exact `-s` and `-qO-`
spellings; their meaning still depends on which invocation owns the argument.

Logical tree v4 replaces the v3 SSH-specific fields with a generic call operation:
`call.optionParts(program, switches, valued, trailing, separator, positionals)`. Arguments
are literals: a public executable name, three space-separated option lists and
a single delimiter (`:`, `=`, `,`, `/`) or `''` for the whole value, and the
required number of positional operands (0–8). Only listed options can follow the first positional. Attached
short operands, short flag clusters, `--long=value`, and `--` are handled
without treating a consumed operand as a new option. Dynamic or unrepresented
CLI syntax is unknown; a different literal program yields an empty list.

Each entry carries `Flag` (`''` for the positional) and `Fields`. A field has
a lexical `Class` and a bounded unsigned `Number` (`-1` for non-decimals);
bracketed fields keep internal delimiters. Private host, path and argument
spellings are not returned. Snippets interpret these facts as roles;
`unresolved()` returns CEL unknown for an unsupported form. For example,
`business-configs/bashguard/snippets/ssh_forwards.cel` defines forwarding
direction and port ownership, not a decision. Replay historical v3 bundles
with their pinned v3 executable.

`call.cliIs('name')` tests a literal executable, including names outside the
display vocabulary. On an argument, `arg.cliIs('-x')` tests an exact option
spelling or a short punctuation selector. A program name cannot be used to
compare private operand text. Dynamic words are unknown. This is a spelling
comparison; use `optionParts` when the distinction requires a consumed operand.

`arg.shortBundle('abc')` matches a single dash followed by one or more
letters or digits from the supplied alphabet, with a 64-byte token limit.
It checks the entire token without assigning option roles. The guarded
alphabet must be a nonempty literal of at most 62 ASCII letters and digits.
`arg.LexicalClass` describes a static argument. A lone `-` is `dash`;
any longer word starting with `-` (including `--`) is `option`, even when
used as a value. Other words use the same classes as an unsplit option field.
Use `arg.Static` to guard an observation on a potentially dynamic argument.

`arg.taggedIs(tag, body, allowModifiers)` tests a static argument of the form
`TAG:value`. Tags are case-sensitive uppercase identifiers. An empty `body`
only checks for a nonempty value; otherwise the first comma-delimited field
must exactly equal the supplied public command word and optional public switch.
`false` excludes comma suffixes, `true` leaves their meaning unchecked. This
operation never returns the underlying value. A dynamic argument is unknown.

`call.sameArg(left, right)` tests whether two distinct zero-based argument
positions after the program have identical decoded literal values. Missing or
identical positions do not match, and a dynamic word is unknown.
`arg.PathLayout` distinguishes a leading `/` (`absolute_path`) from a bounded
`[user@]host:/path` spelling (`authority_path`); other static words have an
empty layout. These observations do not expose the words or resolve files.
`arg.PublicPathTail` returns only the recognized leaf of a static absolute
path, including its immediate parent when both spellings are public. An
unrecognized leaf yields an empty string. Dynamic words are unknown.

Follow named edges when ownership matters. `LastStage` selects the last
immediate stage; `BodyCalls` selects immediate calls in `Body`. `Redirects`
belong to the statement that owns them and retain their order.
`DefaultStdinRead` means a `<` redirect with an omitted descriptor. `Args`
exclude the program. A word's `Parts` preserve quoting and expansions.
Argument words expose approved literal spellings through `PublicToken` and
`PublicFlag`; these fields do not establish an operand's role. Substitutions
have their own `Body`. Case statements have `Branches` with `Patterns` and
`Body`; tests and arithmetic preserve expression edges; assignments preserve
array `Elements`, `Index`, and value `Parts`.

Use `tree.walk(depth, crossScopes)` or `node.walk(depth, crossScopes)` to
search owned edges, starting with immediate children at depth 1. Depth must
be 1–32; at most 512 nodes are returned. With `false`, the walk sees a nested
subshell, function, substitution or coprocess but stops at its boundary.
Use `true` to enter those scopes, or select a scope node before walking it.
Aliases such as `From`, `To` and `BodyCalls` do not add extra visits. The
older `node.descendants(depth)` remains available for depths 1–8 with a
128-node cap and no crossing of nested scope boundaries. An encountered
opaque node or an over-budget walk yields unknown. Unknown predicates
abstain with `insufficient_tree_evidence`, distinct from a clean near miss.
The tree describes Bash syntax and supported command forms.

### Bundle identity and client serialization

`bundle_sha256` is lowercase hex SHA-256 of the **exact bytes of the JSON
object value** in the HTTP body, from its `{` through its matching `}`.
Whitespace outside that value is excluded. Internal whitespace, object key
order, and escapes are significant. This is the same native digest reported
in each result, not a digest of parsed/re-encoded JSON.

Serialize the bundle once, retain those UTF-8 bytes, and splice them as the
raw `bundle` value into an envelope whose version and rows are independently
JSON-encoded. Hash those same bundle bytes (without trailing line endings
outside the value), and send the assembled body unchanged. Do not pass that
envelope to a second JSON serialization step that might compact or escape the
bundle. Check the returned runtime pin, bundle digest, and row IDs before
accepting results. Keep the same pin and bundle bytes for replay.

## Offline image packaging and replay

Compile on Linux with the desired architecture, a pinned Go toolchain, and
the `go.sum`-verified modules already in its cache. The Docker packaging step
uses `scratch` and copies only the static executable; it does not download a
base image, a toolchain, or modules.

From `bashguard/`, for the local Linux architecture:

```sh
(
  set -eu
  build=$(mktemp -d)
  trap 'rm -f -- "$build/bashguard-http"; rmdir -- "$build"' EXIT
  CGO_ENABLED=0 GOTOOLCHAIN=local GOPROXY=off \
    go build -mod=readonly -trimpath -buildvcs=false \
    -o "$build/bashguard-http" ./cmd/bashguard-http
  pin=$("$build/bashguard-http" -version)
  image="codebench/bashguard:${pin#sha256:}"
  docker build --network=none --file "$PWD/Dockerfile.http" --tag "$image" "$build"
  printf 'Runtime pin: %s\nDeployment image: %s\n' "$pin" "$image"
  docker image inspect --format '{{.Id}}' "$image"
)
```

Set `CODEBENCH_BASHGUARD_IMAGE` in the private deployment env file to the
verified image reference and set the evaluator registration's expected runtime
version to the exact `sha256:…` pin. The default image name is intentionally
unconfigured, and Compose does not pull a substitute. The executable reads and
hashes its own running image at startup; neither a caller nor a container
environment variable can set the returned identity. Retain the image and its
recorded image ID (`docker image save` to the release artifact store, or an
immutable registry digest) with the runtime pin. Replays should load/use that
artifact, not rebuild it: Go toolchain or target changes can change the pin.

Masked capture requires this binary's `/v1/analyze`, learned-allow shape guard
and checked CEL literal gate. Build and publish the new immutable image using
the above procedure.
Pair the image with the new `runtime_version` and the SHA-256 of the exact
`business-configs/bashguard/guide.json` bytes in the rule registration. Confirm
`/v1/version`, `/v1/analyze`, `/v1/inspect`, and `/v1/preview` against the pinned
image before enabling capture.
Old attempts do not resume under the new runtime, guide, or masked batch
descriptor; keep old images for reproducing old evidence rather than overriding
the pins.
