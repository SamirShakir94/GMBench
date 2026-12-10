"""Check all authored answer keys offline. Does not change exact-match scoring."""

from check_dhaka import validate as dhaka
from check_rubick import validate as rubick
from check_skadi import validate as skadi

if __name__ == "__main__":
    for name, check in (("Dhaka", dhaka), ("Skadi", skadi), ("Rubick", rubick)):
        print(f"{name}: {check()}")
