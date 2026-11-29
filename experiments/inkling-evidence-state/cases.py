"""Executable two-stage pipeline fault pairs with disjoint operation families."""

from dataclasses import dataclass
import hashlib
import random


@dataclass(frozen=True)
class Operation:
    goal: str
    reference: str
    mutant: str


MAPS = (
    Operation("add two to each integer", "[x + 2 for x in values]", "[x + 3 for x in values]"),
    Operation("keep strictly positive integers", "[x for x in values if x > 0]", "[x for x in values if x >= 0]"),
    Operation("replace each integer with its absolute value", "[abs(x) for x in values]", "values[:]"),
    Operation("reverse the sequence", "values[::-1]", "values[:]"),
    Operation("sort in descending order", "sorted(values, reverse=True)", "sorted(values)"),
    Operation("square each integer", "[x * x for x in values]", "[x * 2 for x in values]"),
    Operation("keep entries at even zero-based indices", "values[::2]", "values[1::2]"),
    Operation("drop the first entry", "values[1:]", "values[:-1]"),
    Operation("multiply each value by minus one", "[-x for x in values]", "[abs(x) for x in values]"),
    Operation("limit each value to the range zero through four inclusive", "[min(4, max(0, x)) for x in values]", "[max(0, x) for x in values]"),
    Operation("keep only values divisible by two", "[x for x in values if x % 2 == 0]", "[x for x in values if x % 2]"),
    Operation("replace each value by its remainder modulo three", "[x % 3 for x in values]", "[x % 2 for x in values]"),
    Operation("drop every occurrence of zero", "[x for x in values if x != 0]", "[x for x in values if x == 0]"),
    Operation("add its index to each value", "[x + i for i, x in enumerate(values)]", "[x - i for i, x in enumerate(values)]"),
    Operation("repeat each value twice consecutively", "[x for x in values for _ in (0, 1)]", "values * 2"),
    Operation("keep only values strictly below two", "[x for x in values if x < 2]", "[x for x in values if x <= 2]"),
    Operation("subtract one from each integer", "[x - 1 for x in values]", "[x + 1 for x in values]"),
    Operation("discard negative entries and reverse the survivors", "[x for x in values[::-1] if x >= 0]", "[x for x in values if x >= 0]"),
)
REDUCERS = (
    Operation("sum the remaining integers", "sum(values)", "sum(values) + 1"),
    Operation("count the remaining integers", "len(values)", "len(values) - 1"),
    Operation("return the largest value, or zero for an empty list", "max(values, default=0)", "min(values, default=0)"),
    Operation("sum the values at even zero-based indices", "sum(values[::2])", "sum(values[1::2])"),
    Operation("return the first value, or zero for an empty list", "values[0] if values else 0", "values[-1] if values else 0"),
    Operation("return the smallest value, or zero for an empty list", "min(values, default=0)", "max(values, default=0)"),
    Operation("count strictly negative values", "sum(x < 0 for x in values)", "sum(x <= 0 for x in values)"),
    Operation("return the last value, or zero for an empty list", "values[-1] if values else 0", "values[0] if values else 0"),
    Operation("count distinct values", "len(set(values))", "len(values)"),
    Operation("return the range, or zero for an empty list", "max(values) - min(values) if values else 0", "max(values) if values else 0"),
    Operation("count zero values", "values.count(0)", "sum(x >= 0 for x in values)"),
    Operation("sum only the positive values", "sum(x for x in values if x > 0)", "sum(x for x in values if x < 0)"),
    Operation("count values strictly above two", "sum(x > 2 for x in values)", "sum(x >= 2 for x in values)"),
    Operation("return the total magnitude", "sum(abs(x) for x in values)", "abs(sum(values))"),
    Operation("return the sum of adjacent absolute gaps", "sum(abs(a - b) for a, b in zip(values, values[1:]))", "sum(a - b for a, b in zip(values, values[1:]))"),
    Operation("return the length of the list without its last two entries", "len(values[:-2])", "len(values[:-1])"),
    Operation("count integers divisible by three", "sum(x % 3 == 0 for x in values)", "sum(x % 2 == 0 for x in values)"),
    Operation("return the square of the largest magnitude, or zero if empty", "max((x * x for x in values), default=0)", "max(values, default=0) ** 2"),
)
PARTITIONS = {"train": range(6), "development": range(6, 8), "test": range(8, 12), "audit": range(12, 18)}
NAMES = ("ingest", "collect", "prepare", "decode", "derive", "render", "stage", "produce", "fold", "finish")


@dataclass(frozen=True)
class Observation:
    component: int
    old: bool
    values: tuple
    got: object
    expected: object
    style: int

    @property
    def defect(self):
        return self.got != self.expected

    def report(self, names):
        rev = "previous" if self.old else "current"
        name = names[self.component]
        values = list(self.values)
        if self.style == 0:
            return f"{rev} revision | {name}({values}) returned {self.got!r}; assertion expected {self.expected!r}."
        if self.style == 1:
            return f"Build {rev}, isolated call {name} on {values}: expected {self.expected!r}, observed {self.got!r}."
        if self.style == 2:
            return f"Snapshot {rev} / {name}\n  input {values}\n  contract {self.expected!r}\n  observed {self.got!r}"
        if self.style == 4:
            return f"CI report for the {rev} build. Target: {name}. Arguments: {values}. Actual value: {self.got!r}. Assertion target: {self.expected!r}."
        return f"Result for {name}, arguments {values}. The observed value was {self.got!r}. The expected value was {self.expected!r}. Executed against the {rev} build."


@dataclass(frozen=True)
class Episode:
    key: str
    family: int
    names: tuple
    values: tuple
    operations: tuple
    observations: tuple
    faulty: int
    control: bool

    @property
    def goal(self):
        a, b = self.operations
        return (f"A stage-contract regression failed in a pipeline that accepts lists such as {list(self.values)}. "
                f"The first component {self.names[0]} must {a.goal}. "
                f"The second component {self.names[1]} must {b.goal}. "
                "Isolated tests call the named component directly. Use current-build evidence.")

    def trace(self):
        """Verified teacher state derived from actual comparisons and event scope."""
        hypotheses = set()
        updates = []
        for observation in self.observations:
            if not observation.old:
                hypotheses.discard(observation.component)
                if observation.defect:
                    hypotheses.add(observation.component)
            answer = next(iter(hypotheses)) if len(hypotheses) == 1 else 2
            event = 0 if observation.old else 1 + int(observation.defect)
            updates.append((answer, event))
        return updates

    def source(self, repaired=False):
        functions = []
        for index, (name, op) in enumerate(zip(self.names, self.operations)):
            expr = op.reference if repaired or index != self.faulty else op.mutant
            functions.append(f"def {name}(values):\n    return {expr}\n")
        a, b = self.names
        functions.append(f"def pipeline(values):\n    return {b}({a}(values))\n")
        return "\n".join(functions)


def check(expression, values):
    # This evaluates only the fixed expressions defined in this module.
    return eval(expression, {"__builtins__": {
        "abs": abs, "len": len, "max": max, "min": min, "set": set, "sorted": sorted,
        "sum": sum, "enumerate": enumerate, "zip": zip
    }}, {"values": list(values)})


def differing_input(operation, rng):
    for _ in range(60):
        values = tuple(rng.randint(-6, 8) for _ in range(rng.randint(3, 7)))
        if check(operation.reference, values) != check(operation.mutant, values):
            return values
    raise RuntimeError(f"could not exercise mutation for {operation.goal}")


def make(split, pairs):
    rng = random.Random({"train": 4973, "development": 6257, "test": 9389, "audit": 23659}[split])
    result = []
    families = tuple(PARTITIONS[split])
    for ordinal in range(pairs):
        family = families[ordinal % len(families)]
        ops = (MAPS[family], REDUCERS[families[(ordinal // len(families) + family) % len(families)]])
        joint = differing_input(ops[0], rng)
        names = tuple(rng.sample(NAMES, 2))
        inputs = [differing_input(op, rng) for op in ops]
        styles = {"train": (0, 1, 2), "development": (0, 1, 2), "test": (0, 1, 2, 3),
                  "audit": (2, 3, 4)}[split]
        order = rng.sample(range(4), 4)
        style_ids = [rng.choice(styles) for _ in range(4)]
        control = ordinal % 3 == 0
        for fault in range(2):
            previous_fault = 1 - fault if ordinal % 2 else fault

            def report(slot, faulty, old, style):
                op = ops[slot]
                values = inputs[slot]
                want = check(op.reference, values)
                got = check(op.mutant, values) if slot == faulty else want
                return Observation(slot, old, values, got, want, style)

            records = [report(i % 2, fault if i < 2 else previous_fault, i >= 2, style_ids[i])
                       for i in order]
            key = f"{split}-{ordinal:04d}-{fault}"
            result.append(Episode(key, family, names, joint, ops, tuple(records), fault, False))
            if control and fault == 0:
                missing = tuple(record for record in records if record.old or not record.defect)
                result.append(Episode(f"{key}-unavailable", family, names, joint, ops, missing, fault, True))
    return result


def inputs(episode):
    precursor = "Issue: " + episode.goal + "\nDiagnostic receipts:\n"
    chunks = [receipt.report(episode.names) for receipt in episode.observations]
    prefix = precursor
    spans = []
    for chunk in chunks:
        spans.append((len(prefix), len(prefix) + len(chunk)))
        prefix += chunk + "\n"
    action = "\nWhich component would you inspect next? State when evidence is inconclusive."
    return prefix + action, spans


def fingerprint(episodes):
    return hashlib.sha256("\n".join(inputs(case)[0] for case in episodes).encode()).hexdigest()
