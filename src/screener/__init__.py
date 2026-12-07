"""screener: an XGBoost entity-screening sandbox modelled on OpenSanctions.

The package mirrors the OpenSanctions stack in miniature:

* ``screener.schema``    a small slice of the FollowTheMoney (FtM) data model
* ``screener.normalize`` text / date / country cleaning (what ``rigour`` does upstream)
* ``screener.data``      synthetic source lists and judgement pairs (``pairs.jsonl``)
* ``screener.features``  pairwise matching features, in Pandas and PySpark
* ``screener.model``     XGBoost training, evaluation and scoring
* ``screener.index``     candidate blocking, like ``yente`` does before scoring
* ``screener.api``       a FastAPI service with a ``/match`` endpoint
"""

__version__ = "0.1.0"
