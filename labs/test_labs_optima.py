"""certified optimum テーブルの検証(OEIS A102780 vs 自前 brute force)。

実行: python3 labs/test_labs_optima.py
"""

import sys

from labs_optima import ESTAR_TABLE, estar, fstar, gray_brute_optimum


def test_table_shape():
    # N=1..66 が揃っている
    assert set(ESTAR_TABLE.keys()) == set(range(1, 67)), "table は N=1..66"
    assert ESTAR_TABLE[1] == 0
    assert ESTAR_TABLE[66] == 257
    assert estar(67) is None


def test_table_matches_brute():
    """N=2..22 で OEIS テーブル == 自前 Gray-brute(certified 相互検証)。"""
    for n in range(2, 23):
        e_brute, _ = gray_brute_optimum(n)
        assert ESTAR_TABLE[n] == e_brute, (
            f"N={n}: OEIS table={ESTAR_TABLE[n]} != brute={e_brute}"
        )


def test_merit_factor_known_barker():
    # Barker 13: F = 169/(2*6) = 14.0833...
    assert abs(fstar(13) - 169 / 12) < 1e-9
    # Barker 11: F = 121/(2*5) = 12.1
    assert abs(fstar(11) - 12.1) < 1e-9


def test_measurement_window_present():
    # QE-MTS 測定窓 N=27..37 の E* が全部入っていること
    for n in range(27, 38):
        assert estar(n) is not None and estar(n) > 0, f"N={n} missing"


def run():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as ex:
            failed += 1
            print(f"  FAIL  {t.__name__}: {ex}")
        except Exception as ex:  # noqa
            failed += 1
            print(f"  ERROR {t.__name__}: {type(ex).__name__}: {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
