"""Build a portable voice evaluation report from sealed results and WAV files."""

from argparse import ArgumentParser
from hashlib import sha256
from html import escape
import io
import json
import math
import operator
from pathlib import Path
import re
import shutil
from string import Template
from tempfile import TemporaryDirectory
from urllib.parse import quote
import wave


ASSETS = Path(__file__).parent
OBSERVATORY_STATIC = ASSETS.parents[2] / "training_suite/observatory/static"
OBSERVATORY_ASSETS = {"observatory.css": "style.css", **{
    f"observatory-{name}": name for name in ("util.js", "curriculum.js", "resources.js", "app.js")
}}
COMPARISONS = {">=": operator.ge, "<=": operator.le, "<": operator.lt, "=": operator.eq}
REVIEW_COMMON_ASSETS = {"index.html", "observatory.css", "report.css", "ratings.csv"}
REVIEW_ASSET_SETS = (
    REVIEW_COMMON_ASSETS | {"blind-review.js"},
    REVIEW_COMMON_ASSETS | {"point-cue-review.css", "point-cue-review.js"},
    REVIEW_COMMON_ASSETS | {"transcription-review.js"},
)
RECORDING_ASSETS = {"index.html", "recording-packet.js", "recording-worklet.js",
                    "registration.json", "observatory.css", "report.css"}


def pinned(path, checksum):
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def resolve(value, records):
    if not isinstance(value, dict):
        return value
    pointer = value["pointer"]
    if pointer and not pointer.startswith("/"):
        raise ValueError("Evidence references require a JSON pointer")
    entry = records[value["source"]]
    for component in pointer.split("/")[1:]:
        key = component.replace("~1", "/").replace("~0", "~")
        entry = entry[int(key)] if isinstance(entry, list) else entry[key]
    return entry


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("A measured value must be a finite number")
    return value


def measurement(value, records):
    if value is None:
        return None
    numerator = finite(resolve(value["value"], records))
    denominator = finite(resolve(value["denominator"], records)) if "denominator" in value else None
    if denominator is not None and (denominator <= 0 or numerator < 0):
        raise ValueError("A ratio requires a nonnegative count and a positive denominator")
    return {"value": numerator, "denominator": denominator,
            "scalar": numerator if denominator is None else numerator / denominator}


def format_measurement(value, unit):
    if value is None:
        return "—"
    if (denominator := value["denominator"]) is not None:
        return f'{value["value"]:g}/{denominator:g} <small>({value["scalar"]:.1%})</small>'
    return f'{value["value"]:.4g}' + (f' {escape(unit)}' if unit else "")


def metric_rows(metrics, records):
    rows = []
    for metric in metrics:
        row = {field: metric[field] for field in ("name", "detail", "group")}
        row["unit"] = metric.get("unit", "")
        row["baseline"], row["candidate"] = (measurement(metric.get(arm), records) for arm in ("baseline", "candidate"))
        row["evidence"] = sorted({value["source"] for arm in ("baseline", "candidate")
                                  for value in (metric.get(arm) or {}).values() if isinstance(value, dict)})
        if rule := metric.get("gate"):
            target = resolve(rule["target"], records)
            if target is None:
                raise ValueError("A pre-registered gate requires a target even while evidence is pending")
            threshold = finite(target)
            measure = row["candidate"]
            row["status"] = ("pending" if measure is None else
                             "pass" if COMPARISONS[rule["operator"]](measure["scalar"], threshold) else "miss")
            row["gate"] = {"operator": rule["operator"], "target": threshold, "display": rule["display"]}
        else:
            row["status"] = "diagnostic"
        rows.append(row)
    return rows


def render_metrics(rows, arms):
    groups = dict.fromkeys(row["group"] for row in rows)
    blocks = []
    for group in groups:
        markup = []
        for row in rows:
            if row["group"] != group:
                continue
            name = escape(row["name"])
            info = escape(row["detail"])
            stats = "".join(f'<td>{format_measurement(row[arm], row["unit"])}</td>' for arm in ("baseline", "candidate"))
            gate = escape(row["gate"]["display"]) if "gate" in row else ""
            status = row["status"]
            markup.append(f'<tr><th scope="row">{name}<small>{info}</small></th>{stats}'
                          f'<td><span class="state {status}">{status.title()}</span><small>{gate}</small></td></tr>')
        blocks.append(f'<h3>{escape(group)}</h3><div class="table-wrap" tabindex="0" aria-label="{escape(group)}">'
                      f'<table><thead><tr><th scope="col">Measure</th><th scope="col">{escape(arms["baseline"])}</th>'
                      f'<th scope="col">{escape(arms["candidate"])}</th><th scope="col">Decision</th></tr></thead>'
                      f'<tbody>{"".join(markup)}</tbody></table></div>')
    return "".join(blocks)


def publish_audio(examples, records, root, output):
    published = []
    (output / "audio").mkdir()
    for index, example in enumerate(examples, 1):
        tracks = []
        for arm, track in enumerate(example["tracks"], 1):
            checksum = resolve(track["sha256"], records)
            data = pinned(root / track["path"], checksum)
            with wave.open(io.BytesIO(data), "rb") as wav:
                rate, seconds = wav.getframerate(), wav.getnframes() / wav.getframerate()
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or seconds <= 0:
                    raise ValueError("Published clips must contain mono PCM16")
            name = f"audio/example-{index:02d}-{arm:02d}.wav"
            (output / name).write_bytes(data)
            tracks.append({"file": name, "label": track["label"], "sha256": checksum,
                           "sample_rate_hz": rate, "duration_s": seconds,
                           "transcript": resolve(track.get("transcript"), records),
                           "transcript_source": track.get("transcript_source")})
        item = {"id": example["id"], "reference": resolve(example["reference"], records), "tracks": tracks}
        for field in ("direction", "queue_text"):
            if field in example:
                value = resolve(example[field], records)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{field} must contain the registered text")
                item[field] = value
        published.append(item)
    return published


def render_audio(examples):
    articles = []
    for index, example in enumerate(examples, 1):
        tracks = []
        for take in example["tracks"]:
            caption = escape(take["label"])
            file = escape(take["file"])
            text = ""
            if take["transcript"]:
                text = (f'<details><summary>{escape(take["transcript_source"] or "Transcript")}</summary>'
                        f'<p>{escape(take["transcript"])}</p></details>')
            tracks.append(f'<div class="take"><strong>{caption}</strong><small>{take["duration_s"]:.1f} s</small>'
                          f'<audio controls preload="none" aria-label="Example {index}, {caption}" src="{file}">'
                          f'<a href="{file}">Download {caption}</a></audio>{text}</div>')
        case = quote(str(example["id"]), safe="")
        direction = f'<p><strong>Delivery</strong> {escape(example["direction"])}</p>' if "direction" in example else ""
        articles.append(f'<article class="example"><div class="example-title"><h3>Example {index}</h3>'
                        f'<a href="lab.html?example={case}">Use in live lab</a></div><p>{escape(example["reference"])}</p>'
                        f'{direction}<div class="takes">{"".join(tracks)}</div></article>')
    return "".join(articles)


def publish_listening_reviews(reviews, root, output):
    published = []
    for review in reviews:
        name = review["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError("Use a lowercase listening review ID with letters, digits and hyphens")
        source = (root / review["directory"]).resolve(strict=True)
        receipt = review["receipt"]
        files = json.loads(pinned(root / receipt["path"], receipt["sha256"]))["files"]
        assets = {path for path in files if not path.startswith("audio/")}
        audio = files.keys() - assets
        if (assets not in REVIEW_ASSET_SETS or not audio
                or any(not re.fullmatch(r"audio/[a-zA-Z0-9_-]+\.wav", path) for path in audio)):
            raise ValueError("A listening review receipt must contain only the reviewer assets and WAV files")
        destination = output / "listening" / name
        (destination / "audio").mkdir(parents=True)
        publish_packet_assets(source, destination, files)
        published.append({**{key: review[key] for key in ("id", "title", "description")},
                          "path": f"listening/{name}/index.html", "receipt_sha256": receipt["sha256"]})
    return published


def publish_packet_assets(source, destination, files):
    for path, checksum in files.items():
        original = source / path
        if original.is_symlink() or not original.resolve().is_relative_to(source):
            raise ValueError("Packet assets must be contained in their registered directory")
        (destination / path).write_bytes(pinned(original, checksum))


def publish_recording_packets(packets, root, output):
    published = []
    for packet in packets:
        name = packet["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
            raise ValueError("Use a lowercase recording packet ID with letters, digits and hyphens")
        source = (root / packet["directory"]).resolve(strict=True)
        receipt = packet["receipt"]
        files = json.loads(pinned(root / receipt["path"], receipt["sha256"]))["files"]
        if files.keys() != RECORDING_ASSETS:
            raise ValueError("A recording packet may publish only the registered microphone worksheet assets")
        destination = output / "recordings" / name
        destination.mkdir(parents=True)
        publish_packet_assets(source, destination, files)
        published.append({**{key: packet[key] for key in ("id", "title", "description")},
                          "path": f"recordings/{name}/index.html", "receipt_sha256": receipt["sha256"]})
    return published


def render_recording_packets(packets):
    if not packets:
        return ""
    entries = "".join(f'<li><strong><a href="{escape(packet["path"], quote=True)}">{escape(packet["title"])}</a></strong>'
                      f'<span>{escape(packet["description"])}</span></li>' for packet in packets)
    return ('<details class="panel report-section" id="recordings" open><summary>Record matched readings</summary>'
            f'<div class="card methods"><ul class="qualification">{entries}</ul></div></details>')


def render_listening_reviews(reviews):
    if not reviews:
        return ""
    entries = "".join(f'<li><strong><a href="{escape(review["path"], quote=True)}">{escape(review["title"])}</a></strong>'
                      f'<span>{escape(review["description"])}</span></li>' for review in reviews)
    return ('<details class="panel report-section" id="reviews" open><summary>Blind listening reviews</summary>'
            '<div class="card methods"><p>Download the ratings CSV after listening and return it to the organizer.</p>'
            f'<ul class="qualification">{entries}</ul></div></details>')


def training_page():
    page = (OBSERVATORY_STATIC / "index.html").read_text(encoding="utf-8")
    page = page.replace('<html lang="en"', '<html lang="en" data-observatory-state="api/training-state"', 1)
    page = page.replace('</head>', '<link rel="stylesheet" href="report.css">\n'
                        '<script src="dashboard.js" defer></script>\n</head>', 1)
    navigation = ('<nav class="page-links" aria-label="Evaluation navigation"><a href="index.html">Report</a>'
                  '<a href="lab.html">Live lab</a><a href="training.html" aria-current="page">Training</a></nav>')
    page = page.replace('<div class="host" id="host"></div>', f'{navigation}<div class="host" id="host"></div>', 1)
    page = page.replace('<div class="clock" id="clock"></div>',
                        '<div class="clock" id="clock"></div><button type="button" id="copy-share" class="control" hidden>'
                        'Copy share link</button><span id="share-feedback" class="visually-hidden" role="status"></span>', 1)
    for published, source in OBSERVATORY_ASSETS.items():
        page = page.replace(f'"/static/{source}"', f'"{published}"')
    return page


def gate_status(rows, aggregation):
    def all_pass(statuses):
        return "miss" if "miss" in statuses else "pending" if not statuses or "pending" in statuses else "pass"

    if aggregation == "all":
        return all_pass([row["status"] for row in rows if "gate" in row])
    if aggregation == "any_group":
        groups = {}
        for row in rows:
            if "gate" in row:
                groups.setdefault(row["group"], []).append(row["status"])
        statuses = [all_pass(group) for group in groups.values()]
        return "pass" if "pass" in statuses else "pending" if not statuses or "pending" in statuses else "miss"
    raise ValueError("Unknown registered gate aggregation")


def build(manifest, output, root):
    raw = manifest.read_bytes()
    spec = json.loads(raw)
    if spec["schema"] != 1:
        raise ValueError("Unsupported presentation manifest")
    records = {name: json.loads(pinned(root / entry["path"], entry["sha256"])) for name, entry in spec["sources"].items()}
    provenance = {name: {"label": entry["label"], "sha256": entry["sha256"]} for name, entry in spec["sources"].items()}
    rows = metric_rows(spec["metrics"], records)
    primary = [row["status"] for row in rows if "gate" in row]
    decision = spec.get("registered_decision")
    if decision is not None and not isinstance(decision, dict):
        raise ValueError("The registered decision requires a reference to pinned evidence")
    status = gate_status(rows, decision.get("gate_aggregation", "all") if decision else "all")
    stage = {"miss": "Component gate missed", "pending": "Awaiting evidence", "pass": "Component gates passed"}[status]
    if decision is not None:
        eligible = resolve(decision, records)
        if type(eligible) is not bool:
            raise ValueError("The registered decision must resolve to a boolean")
        if "pending" in primary or status != ("pass" if eligible else "miss"):
            raise ValueError("The report gates disagree with the sealed registered decision")
        stage = "Registered gates passed" if eligible else "Registered gate missed"
    facts = "".join(f'<div><dt>{escape(item["label"])}</dt><dd>{escape(item["value"])}</dd></div>' for item in spec["setup"])
    methods = "".join(f'<li>{escape(item)}</li>' for item in spec["method"])
    pending = "".join(f'<li><strong>{escape(item["name"])}</strong><span>{escape(item["detail"])}</span></li>'
                      for item in spec["qualifications"])
    sources = "".join(f'<li><span>{escape(item["label"])}</span><code>{escape(item["sha256"])}</code></li>'
                      for item in provenance.values())
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    with TemporaryDirectory(prefix=".voice-report-", dir=output.parent) as temp:
        directory = Path(temp) / "report"
        directory.mkdir()
        examples = publish_audio(spec["audio"]["examples"], records, root, directory)
        reviews = publish_listening_reviews(spec.get("listening_reviews", []), root, directory)
        recordings = publish_recording_packets(spec.get("recording_packets", []), root, directory)
        data = {"schema": 1, "manifest_sha256": sha256(raw).hexdigest(),
                **{name: spec[name] for name in ("title", "date", "scope", "setup", "method", "qualifications")},
                "verdict": status, "sources": provenance, "metrics": rows,
                "selection": spec["audio"]["selection"], "examples": examples}
        if decision is not None:
            data["registered_decision"] = {**decision, "passed": eligible}
        if reviews:
            data["listening_reviews"] = reviews
        if recordings:
            data["recording_packets"] = recordings
        (directory / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        template = Template((ASSETS / "report.html").read_text(encoding="utf-8"))
        page = template.substitute(title=escape(spec["title"]), date=escape(spec["date"]), scope=escape(spec["scope"]),
                                   summary=escape(spec["summary"]), status=status, stage=stage, setup=facts,
                                   metrics=render_metrics(rows, spec["arms"]), examples=render_audio(examples),
                                   selection=escape(spec["audio"]["selection"]), method=methods, qualifications=pending,
                                   sources=sources, listening_reviews=render_listening_reviews(reviews),
                                   recording_packets=render_recording_packets(recordings))
        (directory / "index.html").write_text(page, encoding="utf-8")
        for published, source in OBSERVATORY_ASSETS.items():
            shutil.copyfile(OBSERVATORY_STATIC / source, directory / published)
        for asset in ("report.css", "dashboard.js", "lab.html", "lab.js", "capture-worklet.js"):
            shutil.copyfile(ASSETS / asset, directory / asset)
        (directory / "training.html").write_text(training_page(), encoding="utf-8")
        directory.rename(output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.manifest, args.out, args.input_root or args.manifest.parent)
