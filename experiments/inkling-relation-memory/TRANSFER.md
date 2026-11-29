# Frozen-checkpoint transfer

The original memory weights were frozen. All arms used the same native
IQ3_XS model and normal coda, with one selected token per prompt.
Basilisk offloaded all 49 layers. Paired prompts shared the same graph
and expected answer. Prompt hashes and per-case decisions are recorded
in the compressed evidence.

| Task | Stock | Adapted | Adapted path |
| --- | ---: | ---: | --- |
| Held-out dependency chains, table syntax | 7/88 | 88/88 | Original serial learned memory |
| Same dependency chains, prose | 5/88 | 88/88 | Original serial learned memory |
| Historical route closures, table syntax | 24/48 | 48/48 | Learned edge reader plus breadth-first traversal |
| Same historical routes, airport-code prose | 24/48 | 48/48 | Learned edge reader plus breadth-first traversal |

Dependency stories express synthetic service dependencies in prose and
retain the original query template. They use a new graph seed, 45179.
They require following the chain through a named dependency relation.
The transfer harness still supplies the token positions for the fields.

Flight graphs contain only directional, non-stop routes from the pinned
OpenFlights snapshot. Each of 24 pairs removes exactly one critical
route and changes the correct answer under a 2–5 flight bound. Both
variants were correct for all 24 pairs in each format. The frozen
source and destination projections classified 1,175/1,180 table edges
and 1,174/1,180 prose edges exactly. The flight arm supplies the query
endpoints and bound, reads edge values from Inkling's hidden states,
and traverses the resulting graph with an explicit breadth-first
algorithm. It injects the learned yes/no residual before the original
coda. This measures transfer of the learned edge reader and how it
composes with a graph algorithm. The original serial operator is
evaluated in the dependency rows above.

The OpenFlights routes are historical since their source ceased
updates in 2014. The evaluator downloads the original database from
the pinned revision. The repository tracks aggregate metrics and
trial hashes. [OpenFlights data and license](https://openflights.org/data)

```bash
curl -fL https://raw.githubusercontent.com/jpatokal/openflights/0040481055b69f4c8f01ebdc8ac4feea148be32e/data/routes.dat \
  -o openflights-routes.dat
export PYTHONPATH="$PWD/benchmarks:$PWD/benchmarks/relations"
python benchmarks/relations/transfer.py --library /path/to/native-relations.so \
  --gguf /path/to/Inkling-2-Mini-IQ3_XS.gguf \
  --cuda /path/to/libggml-cuda.so --cpu /path/to/libggml-cpu.so \
  --tokenizer /path/to/Inkling-2-Mini/tokenizer.json \
  --weights weights/inkling-relation-memory.safetensors \
  --routes openflights-routes.dat --output transfer.jsonl
```

Expected routes SHA-256
`bd373706238134f619c624c606dccc74c05c2582a977c489c81de501735f2390`.
The source and destination field grammar and the 26-label vocabulary
bound the transfer cases tested here.
