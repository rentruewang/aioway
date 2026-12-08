# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import rich

print = rich.print

# %%
from aioway._signs.rules import SIGN_RULES
from aioway.ops.codes.lhs import LHS_RULES
from aioway.ops.codes.rhs import RHS_RULES
from aioway.t._utils import _FUNC_NAME_RULES
from aioway.t.faten import FATEN_RULES

# %% [markdown]
# Rule lists already in the repo.

# %%
print(SIGN_RULES)

# %%
print(FATEN_RULES)

# %%
print(_FUNC_NAME_RULES)

# %%
print(LHS_RULES)

# %%
print(RHS_RULES)
