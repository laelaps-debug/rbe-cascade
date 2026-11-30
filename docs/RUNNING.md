# Running rbe-cascade

Five modes. They do not compose: pick one per invocation.

| Command | Needs network | What it does |
|---|---|---|
| `rbe-cascade` | no | Cascade on the synthetic city |
| `rbe-cascade --annex-d` | no | Annex D B2.4 on the synthetic road grid |
| `rbe-cascade --diagnose` | yes | Probe each open-data source, resolve schemas |
| `rbe-cascade --find-area` | yes | Step A1: pick a study area on elevation |
| `rbe-cascade --city paris` | yes | Full model on Ville de Paris open data |

## Start here, in this order

### 1. Confirm the install

```bash
rbe-cascade
```

No network, no credentials, about two seconds. Overall Risk Value should
rise 14.69% with the cascade indicator. If it does not, something is wrong
with the install rather than with the data.

### 2. Settle the open sources

```bash
rbe-cascade --diagnose
```

Probes lighting, signals and Enedis substations both unfiltered and inside
the bounding box, resolves each dataset's geometry column from a live
record, and searches the portal catalog for anything that returns nothing.
This is what answers the open question about Enedis returning zero
substations.

### 3. Choose the study area

```bash
rbe-cascade --find-area --tiles 4
```

Tiles the default Seine corridor into 16 candidates, samples up to 120
assets in each, fetches their elevations and scores the terrain. Prints a
ranked list of acceptable tiles, each with a ready-to-paste `--bbox`.

Acceptance, from `docs/ACTIVATION_PLAN.md`: interquartile elevation spread
at least 3.0 m, and the 15th percentile at least 1.5 m below the median. A
flat tile is rejected however low-lying it is, because a planar fill over
flat ground floods everything at once or nothing at all.

Searching a wider area:

```bash
rbe-cascade --find-area --bbox 2.26 48.81 2.42 48.90 --tiles 6
```

If no tile is accepted, the command says so and exits 2 rather than
pretending. That is a real possible outcome — central Paris may lack the
relief — and the message lists what to try next.

### 4. Run the model on the chosen tile

```bash
rbe-cascade --city paris --max-lamps 100000 \
    --bbox 2.3700 48.8400 2.3863 48.8475
```

`--max-lamps 100000` effectively removes the cap. That matters: the cap is
not a spatial sample, it takes whatever the API returns first, and the
number of assets controls the number of inferred cabinets, which is what
decides whether the cascade can activate at all.

Elevations are cached, so re-running the same tile is fast.

### 5. Annex D, separately

```bash
rbe-cascade --annex-d
```

Runs on the synthetic road grid. It cannot run on Paris yet, because Annex D
B2.4 needs a **road** network and no Paris road dataset is wired up — the
asset registers are street furniture, not roads. Combining `--annex-d` with
`--city paris` is rejected with that explanation rather than silently
ignoring one of them.

## Useful flags

| Flag | Default | Notes |
|---|---|---|
| `--bbox LON_MIN LAT_MIN LON_MAX LAT_MAX` | Seine corridor | Four numbers, in that order |
| `--max-lamps N` | 4000 | Cap on rows fetched; raise it for a real run |
| `--rainfall-mm N` | 62 | Design storm depth |
| `--soil-moisture F` | 0.82 | Antecedent saturation fraction, 0–1 |
| `--cabinet-assignments FILE` | — | CSV `asset_id,cabinet_id`; replaces inference |
| `--cache-dir DIR` | `data/cache` | Fetched records and elevations |
| `--outputs DIR` | `outputs` | Figures and tables |
| `-v` | off | Per-request logging |

## If the cascade comes back inert

The run prints `CASCADE IS INERT` and explains why, rather than leaving a
table of zeros to be misread as a finding. `docs/ACTIVATION_PLAN.md` §5 has
the fallbacks in order. The first one to try is a smaller group size, which
is a one-line change and triples the cabinet count.

## Confirming what the code contacts

Every network mode prints its source manifest before doing anything:

```
Outbound hosts and datasets this run may contact:
  opendata.paris.fr  →  eclairage-public
      Eclairage public (street lighting)  [Ville de Paris]
      licence: ODbL — share-alike on derived databases
      used for: exposed elements: one row per lamp, with id and position
  ...
  No other host is contacted. Run with -v to log every request URL.
```

Add `-v` to log each request as it is made:

```
DEBUG rbe_cascade.paris: GET https://opendata.paris.fr/api/explore/v2.1/
      catalog/datasets/eclairage-public/records?limit=100&offset=0
```

Three hosts, four datasets, and nothing else:

| Host | Endpoint | Dataset | For |
|---|---|---|---|
| `opendata.paris.fr` | `/api/explore/v2.1/catalog/datasets/{id}/records` | `eclairage-public` | Street lighting — the exposed elements |
| `opendata.paris.fr` | same | `signalisation-tricolore` | Traffic signals — a second Urban Sector |
| `opendata.enedis.fr` | `/api/explore/v2.1/catalog/datasets/{id}/records` | `poste-electrique` | HTA/BT substations — the graph's roots |
| `data.geopf.fr` | `/altimetrie/1.0/calcul/alti/rest/elevation.json` | `ign_rge_alti_wld` | Ground height per asset |

`fetch_records` also calls each Opendatasoft portal's catalog endpoint
(`.../catalog/datasets?where=search(...)`) in two situations: to resolve
which column holds a dataset's geometry, and to list candidate datasets when
one returns nothing. Same two hosts, no new ones.

None of these needs a key, a token or an account. To verify that
independently, the manifest is generated from `paris.SOURCE_MANIFEST` and
every request goes through the single function `paris._get_json`, so
`grep -n "urlopen\|_get_json" src/rbe_cascade/paris.py` shows every outbound
call site in the package.
