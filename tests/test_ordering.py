import pytest
from pycalphad import Database

from scheil.ordering import create_ordering_records


@pytest.mark.parametrize('ratios, interstitial', [('0.25 0.75', 3), ('0.5 0.5', 0.5)])
def test_partitioned_ordering_ignores_site_ratios(ratios, interstitial):
    """Compare substitutional sublattices even when their site ratios differ."""
    dbf = Database(f"""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    ELEMENT VA VACUUM 0 0 0 !
    TYPE_DEFINITION % SEQ * !
    TYPE_DEFINITION L GES A_P_D FCC_L12 DIS_PART FCC_A1 ,,,!
    PHASE FCC_A1 % 2 1 {interstitial} !
    CONSTITUENT FCC_A1 :A,B:VA: !
    PHASE FCC_L12 %L 3 {ratios} {interstitial} !
    CONSTITUENT FCC_L12 :A,B:A,B:VA: !
    """)
    record, = create_ordering_records(dbf, ['A', 'B', 'VA'], ['FCC_L12'])
    assert not record.is_disordered([0.9, 0.1, 0.3, 0.7, 1.0])
    assert record.is_disordered([0.6, 0.4, 0.6, 0.4, 1.0])


def test_ordering_uses_expanded_constituents():
    """PyCalphad adds B to the first substitutional sublattice."""
    dbf = Database("""
    ELEMENT A BLANK 0 0 0 !
    ELEMENT B BLANK 0 0 0 !
    TYPE_DEFINITION % SEQ * !
    TYPE_DEFINITION L GES A_P_D ORD DIS_PART DIS ,,,!
    PHASE DIS % 1 1 !
    CONSTITUENT DIS :A,B: !
    PHASE ORD %L 2 0.5 0.5 !
    CONSTITUENT ORD :A:A,B: !
    """)
    record, = create_ordering_records(dbf, ['A', 'B'], ['ORD'])
    assert record.subl_dof == [2, 2]
    assert record.is_disordered([0.6, 0.4, 0.6, 0.4])
