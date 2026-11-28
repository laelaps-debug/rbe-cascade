# Data

Nothing in this folder is committed, and that is a licence decision rather
than a size one.

## Licence

The Ville de Paris layers used by `rbe_cascade.paris` — "Eclairage public"
and "Signalisation lumineuse tricolore" — are published under the **Open
Database License (ODbL)**. ODbL carries a share-alike obligation: a database
derived from an ODbL source must itself be distributed under ODbL, with
attribution.

That applies to the cached extracts this pipeline writes here, and to the
inferred cabinet topology built from them, because both are derived
databases. The *code* in this repository is MIT and is unaffected — ODbL
attaches to the data, not to the software that reads it.

So: the cache stays out of git. If you publish an extract or a derived
dataset, licence it ODbL and attribute it:

> Contains data from the Ville de Paris ("Eclairage public", "Signalisation
> lumineuse tricolore"), used under the Open Database License (ODbL).

Enedis network layers are **Licence Ouverte 2.0**, except "Position
géographique des poteaux électriques HTA et BT" which is **ODbL** because it
incorporates OpenStreetMap content. IGN elevation is Licence Ouverte 2.0.
Enedis states its network data are indicative, carry no accuracy guarantee,
and must not be used in place of a DT-DICT declaration — fine for a risk
model, not fine for anything involving a digger.

## Getting the data

Either let the pipeline fetch it:

```bash
rbe-cascade --city paris
```

which needs network access to `opendata.paris.fr`, `data.geopf.fr` and
`opendata.enedis.fr`, and caches into `data/cache/`.

Or download the exports by hand from the portal and read them with
`rbe_cascade.paris.load_local`, which accepts the CSV, GeoJSON and JSON
exports Opendatasoft offers.

## The field that is missing

The open lighting export does not say which electrical cabinet each lamp is
fed from. The City's maintenance system holds it — the internal schema
documents `COD_ARMOIRE` and `COD_CABLE` — but those columns are dropped from
the public export.

Without them the dependency graph is inferred by spatial grouping, at the
~60-lamps-per-cabinet rate the Ville de Paris lighting CCTP specifies, and
the resulting dependencies are marked low-confidence so the Monte Carlo
bands show what rests on them.

A CADA request to the Ville de Paris for that one field would replace the
inference with the real topology. `--cabinet-assignments` takes a CSV of
`asset_id,cabinet_id` for when it arrives.
