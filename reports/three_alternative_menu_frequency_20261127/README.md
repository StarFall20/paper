# Three-alternative logit frequency checks

This example constructs synthetic three-choice menus and checks matched derivatives and finite-estimation states using exact arithmetic in Python 3.12.

```sh
python verify_three_alternative_menu_frequency_20261127.py --max-order 6 --out examples.json
python recheck_three_alternative_examples_20261127.py examples.json
```

The six verified orders are 1 through 6. Each order produces one unique finite fit, one finite unattained infimum and one objective unbounded below.
