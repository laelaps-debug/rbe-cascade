"""Places people use, and the honesty properties of counting them.

Adding receptors is easy. What is not easy is reporting them without
implying more than the data supports, and every test here is aimed at one
of the three ways that goes wrong:

- an unknown headcount becoming a zero, so a total looks exact while
  silently excluding most of its subject;
- a people figure printed against receptors that have no headcount, so
  "0 people" reads as "nobody affected" when it means "not counted";
- loss of service being reported as harm.
"""

import numpy as np
import pytest

from rbe_cascade import attribution as attr
from rbe_cascade import receptors as rec
from rbe_cascade.hydrology import (
    RainfallEvent,
    direct_failure_probability,
    flood_field,
)
from rbe_cascade.network import (
    ELECTRIC,
    WATER,
    Asset,
    AssetNetwork,
    Dependency,
    propagate,
)
from rbe_cascade.synthetic import build_city


def school(name, x=0.0, people=None, elevation=30.0):
    spec = rec.RECEPTOR_KINDS["school"]
    return Asset(name, "school", x, 0.0, elevation, spec.threshold_m,
                 spec.sector, requires=spec.requires, receptor=True,
                 people=people)


def flooded_city(depth_mm=110.0):
    city = build_city()
    event = RainfallEvent(name="d", depth_mm=depth_mm, duration_h=6.0,
                          soil_moisture=0.82)
    return city, propagate(
        city, direct_failure_probability(city, flood_field(city, event))
    )


class TestAssetContract:
    def test_population_requires_being_a_receptor(self):
        """A lamp with a headcount is a modelling error, not a feature."""
        with pytest.raises(ValueError, match="not marked a receptor"):
            Asset("l1", "streetlight", 0, 0, 1.0, 0.5, "Transport", people=40)

    def test_negative_population_is_rejected(self):
        with pytest.raises(ValueError, match="negative population"):
            school("s1", people=-5)

    def test_unknown_population_is_none_not_zero(self):
        assert school("s1").people is None

    def test_infrastructure_is_not_a_receptor_by_default(self):
        assert Asset("l1", "streetlight", 0, 0, 1.0, 0.5, "T").receptor is False


class TestImpactSummary:
    def test_a_network_without_receptors_says_so(self):
        """Silence is worse than an explicit refusal to answer."""
        net = AssetNetwork(
            [Asset("l", "streetlight", 0, 0, 1.0, 0.5, "Transport")], []
        )
        summary = rec.impact_summary(net, propagate(net, np.array([0.5])))
        assert summary["n_receptors"] == 0
        assert "says nothing about who is affected" in summary["note"]

    def test_expected_counts_are_probabilistic_not_integer(self):
        net = AssetNetwork([school("s1"), school("s2", x=100)], [])
        result = propagate(net, np.array([0.4, 0.2]))
        summary = rec.impact_summary(net, result)
        assert summary["expected_losing_service"] == pytest.approx(0.6)
        assert summary["share_losing_service"] == pytest.approx(0.3)

    def test_people_affected_is_none_when_the_affected_are_uncounted(self):
        """The bug this test exists for.

        One school has a headcount and stays dry; the other has none and
        floods. Reporting "0 people affected" would be read as nobody
        affected. The truth is that the affected one is not counted.
        """
        net = AssetNetwork(
            [school("counted", people=300), school("uncounted", x=100)], []
        )
        summary = rec.impact_summary(net, propagate(net, np.array([0.0, 1.0])))
        assert summary["expected_losing_service"] == pytest.approx(1.0)
        assert summary["expected_people_affected"] is None
        assert "not a statement that nobody is affected" in rec.impact_text(
            summary
        )

    def test_a_people_figure_is_reported_when_the_affected_are_counted(self):
        net = AssetNetwork(
            [school("counted", people=300), school("uncounted", x=100)], []
        )
        summary = rec.impact_summary(net, propagate(net, np.array([1.0, 0.0])))
        assert summary["expected_people_affected"] == pytest.approx(300.0)
        assert summary["affected_coverage"] == pytest.approx(1.0)

    def test_coverage_is_over_the_affected_not_the_register(self):
        """Register coverage says nothing about whether the failures count.

        Ninety-nine counted schools that stay dry and one uncounted school
        that floods is 99% register coverage and 0% coverage of the answer.
        """
        assets = [school(f"dry{i}", x=i * 10.0, people=100) for i in range(99)]
        assets.append(school("wet", x=5000.0))
        net = AssetNetwork(assets, [])
        direct = np.zeros(100)
        direct[99] = 1.0
        summary = rec.impact_summary(net, propagate(net, direct))
        assert summary["population_coverage"] == pytest.approx(0.99)
        assert summary["affected_coverage"] == pytest.approx(0.0)
        assert summary["expected_people_affected"] is None

    def test_the_people_total_is_called_a_floor(self):
        assets = [school("a", people=200), school("b", x=100)]
        net = AssetNetwork(assets, [])
        summary = rec.impact_summary(net, propagate(net, np.array([1.0, 1.0])))
        text = rec.impact_text(summary)
        assert "floor, not a total" in text
        assert summary["expected_loss_uncounted"] == pytest.approx(1.0)

    def test_cascade_share_is_separated_from_direct_flooding(self):
        """The whole argument: a dry school losing power to a wet cabinet."""
        cab = Asset("cab", "feeder_cabinet", 0, 0, 1.0, 0.25, "Energy",
                    provides=frozenset({ELECTRIC}))
        sch = school("s", x=100, elevation=40.0)
        net = AssetNetwork(
            [cab, sch],
            [Dependency("cab", "s", 1.0, 1.0, service_type=ELECTRIC)],
        )
        summary = rec.impact_summary(net, propagate(net, np.array([0.8, 0.0])))
        assert summary["expected_losing_service"] == pytest.approx(0.8)
        assert summary["expected_from_cascade"] == pytest.approx(0.8)

    def test_the_caveat_is_always_present(self):
        """Loss of service is an impact pathway, not an impact."""
        city, result = flooded_city()
        summary = rec.impact_summary(city, result)
        assert "not an impact" in summary["caveat"]


class TestWhoIsAffectedBy:
    def test_a_flooded_cabinet_names_the_schools_it_darkens(self):
        """The combination the rest of the stack was built for."""
        cab = Asset("cab", "feeder_cabinet", 0, 0, 1.0, 0.25, "Energy",
                    provides=frozenset({ELECTRIC}))
        schools = [school(f"s{i}", x=100.0 + i, elevation=40.0, people=200)
                   for i in range(3)]
        deps = [Dependency("cab", s.id, 1.0, 1.0, service_type=ELECTRIC)
                for s in schools]
        net = AssetNetwork([cab, *schools], deps)
        result = propagate(net, np.array([0.9, 0.0, 0.0, 0.0]))

        who = rec.who_is_affected_by(net, result, "cab")
        assert who["n_receptors_affected"] == 3
        assert who["expected_receptors_lost"] == pytest.approx(2.7)
        assert who["expected_people_affected"] == pytest.approx(540.0)
        assert all(r["share_from_this_root"] == pytest.approx(1.0)
                   for r in who["receptors"])

    def test_infrastructure_is_excluded_from_the_receptor_count(self):
        """"Ten assets lost" and "three schools dark" are different claims."""
        city, result = flooded_city()
        att = attr.attribute(city, result)
        top = attr.influence_table(city, result, top=1, attribution=att)[0]
        who = rec.who_is_affected_by(city, result, top["asset_id"], att)
        kinds = {r["kind"] for r in who["receptors"]}
        assert kinds <= set(rec.RECEPTOR_KINDS)
        assert "streetlight" not in kinds

    def test_a_root_that_affects_nobody_returns_an_empty_answer(self):
        city, result = flooded_city()
        lamps = [a for a in city.assets if a.kind == "streetlight"]
        who = rec.who_is_affected_by(city, result, lamps[0].id)
        assert who["n_receptors_affected"] == 0
        assert who["expected_people_affected"] is None


class TestConnectReceptors:
    def test_each_receptor_joins_its_nearest_supplier(self):
        cabs = [
            Asset("near", "feeder_cabinet", 0, 0, 5.0, 0.25, "Energy"),
            Asset("far", "feeder_cabinet", 1000, 0, 5.0, 0.25, "Energy"),
        ]
        deps = rec.connect_receptors([school("s", x=10.0)], cabs)
        assert len(deps) == 1
        assert deps[0].upstream == "near"

    def test_a_receptor_that_does_not_need_the_service_is_not_connected(self):
        """A water-only receptor gains no electrical dependency."""
        water_only = Asset("w", "residence", 0, 0, 30.0, 0.3, "Public Services",
                           requires=frozenset({WATER}), receptor=True)
        cabs = [Asset("cab", "feeder_cabinet", 0, 0, 5.0, 0.25, "Energy")]
        assert rec.connect_receptors([water_only], cabs, ELECTRIC) == []

    def test_edges_carry_the_service_type_and_low_confidence(self):
        cabs = [Asset("cab", "feeder_cabinet", 0, 0, 5.0, 0.25, "Energy")]
        deps = rec.connect_receptors([school("s")], cabs)
        assert deps[0].service_type == ELECTRIC
        assert deps[0].confidence < 0.6  # nearest-supplier is inference

    def test_no_suppliers_means_no_edges(self):
        assert rec.connect_receptors([school("s")], []) == []


class TestRecordConversion:
    def test_rows_become_receptors(self):
        records = [
            {"geo_point_2d": {"lon": 2.35, "lat": 48.85}, "identifiant": "A1",
             "capacite": "120"},
        ]
        assets = rec.records_to_receptors(records, "school",
                                          people_field="capacite")
        assert len(assets) == 1
        assert assets[0].receptor is True
        assert assets[0].people == 120.0
        assert assets[0].requires == rec.RECEPTOR_KINDS["school"].requires

    def test_a_missing_headcount_stays_unknown(self):
        records = [{"geo_point_2d": {"lon": 2.35, "lat": 48.85}}]
        assert rec.records_to_receptors(records, "school",
                                        people_field="capacite")[0].people is None

    def test_an_unparseable_headcount_stays_unknown_not_zero(self):
        records = [{"geo_point_2d": {"lon": 2.35, "lat": 48.85},
                    "capacite": "n/a"}]
        assert rec.records_to_receptors(records, "school",
                                        people_field="capacite")[0].people is None

    def test_rows_without_geometry_are_skipped(self):
        records = [{"identifiant": "A1"},
                   {"geo_point_2d": {"lon": 2.35, "lat": 48.85}}]
        assert len(rec.records_to_receptors(records, "school")) == 1

    def test_an_unknown_kind_is_rejected(self):
        with pytest.raises(ValueError, match="unknown receptor kind"):
            rec.records_to_receptors([], "swimming_pool")

    def test_every_kind_declares_what_it_needs(self):
        for kind, spec in rec.RECEPTOR_KINDS.items():
            assert spec.requires, kind
            assert 0.0 < spec.threshold_m <= 1.0, kind
            assert spec.sector

    def test_building_thresholds_exceed_equipment_thresholds(self):
        """A school is not disabled by the two centimetres that kill a cabinet."""
        from rbe_cascade.synthetic import FAILURE_THRESHOLD_M

        for spec in rec.RECEPTOR_KINDS.values():
            assert spec.threshold_m > FAILURE_THRESHOLD_M["feeder_cabinet"]

    def test_paris_bindings_are_search_terms_not_guessed_identifiers(self):
        """The Enedis lesson, encoded.

        A guessed dataset id returns zero rows with HTTP 200, which reads as
        "nothing here". Search terms resolve to a real identifier and a
        record count, so a miss looks like a miss.
        """
        for kind, terms in rec.RECEPTOR_SEARCH_TERMS.items():
            assert kind in rec.RECEPTOR_KINDS
            assert terms and all(" " in t or t.islower() for t in terms)


class TestSyntheticCity:
    def test_the_city_has_places_people_use(self):
        city = build_city()
        assert [a for a in city.assets if a.receptor]

    def test_receptors_can_be_switched_off(self):
        assert not [a for a in build_city(receptors=False).assets if a.receptor]

    def test_some_receptors_lack_a_headcount(self):
        """The normal state of a municipal register, and the case that
        breaks naive reporting."""
        receptors = [a for a in build_city().assets if a.receptor]
        assert any(a.people is None for a in receptors)
        assert any(a.people is not None for a in receptors)

    def test_receptors_are_their_own_macro_categories(self):
        """Mixing schools and lamps into one sector hides the finding."""
        city = build_city()
        sectors = {a.sector for a in city.assets if a.receptor}
        infra = {a.sector for a in city.assets if not a.receptor}
        assert sectors & infra == set()

    def test_receptors_reach_the_cwa_hierarchy(self):
        from rbe_cascade.pipeline import compare

        city = build_city()
        result = compare(
            city,
            RainfallEvent(name="d", depth_mm=110.0, duration_h=6.0,
                          soil_moisture=0.82),
            n_confidence_samples=20,
        )
        entities = {row["entity"] for row in result.table()}
        assert any("Education" in e for e in entities)
        assert any("school" in e for e in entities)


class TestObjectiveMismatch:
    """Greedy must win on the objective it actually maximises.

    `greedy_hardening_set` maximises total expected service loss removed,
    which is submodular and carries the (1 - 1/e) bound. Response
    effectiveness is computed on the CWA Overall Risk Value, a weighted
    aggregation up a five-level hierarchy that the bound says nothing about.
    Receptors made the gap visible: a Macro Category of four care homes
    weighs as much as one of two hundred lamps, so an asset count and a Risk
    Value disagree about what is worth protecting.

    If greedy ever loses on service loss removed, that IS a defect.
    """

    def test_greedy_wins_the_objective_it_optimises(self):
        from rbe_cascade.pipeline import compare_interventions

        city = build_city()
        result = compare_interventions(
            city,
            RainfallEvent(name="d", depth_mm=110.0, duration_h=6.0,
                          soil_moisture=0.82),
            budget=8,
        )
        by_name = {r["strategy"]: r for r in result.rows}
        greedy = by_name["criticality, greedy"]["service_loss_removed"]
        for label in ("most likely to fail", "criticality, ranked"):
            assert greedy >= by_name[label]["service_loss_removed"] - 1e-9

    def test_both_objectives_are_reported(self):
        """Printing only the Risk Value makes a correct selection look broken."""
        from rbe_cascade.pipeline import compare_interventions

        result = compare_interventions(
            build_city(),
            RainfallEvent(name="d", depth_mm=110.0, duration_h=6.0,
                          soil_moisture=0.82),
            budget=4,
        )
        for row in result.rows:
            assert "service_loss_removed" in row
            assert "relative_pct" in row
