"""Build a betting model from a scikit-learn expression or a reference to your own."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.utils import all_estimators

from ..core import BuildError, load_object
from ._base import BaseBettor, FixedStaking, KellyStaking, ProportionalStaking
from ._classifier import ClassifierBettor
from ._model_selection import BettorGridSearchCV
from ._rules import OddsComparisonBettor


def _build_bettor_namespace() -> dict[str, object]:
    """Return the estimators an inline model expression may name."""
    namespace: dict[str, object] = dict(all_estimators())
    namespace['make_pipeline'] = make_pipeline
    namespace['make_column_transformer'] = make_column_transformer
    namespace['ClassifierBettor'] = ClassifierBettor
    namespace['OddsComparisonBettor'] = OddsComparisonBettor
    namespace['BettorGridSearchCV'] = BettorGridSearchCV
    namespace['FixedStaking'] = FixedStaking
    namespace['ProportionalStaking'] = ProportionalStaking
    namespace['KellyStaking'] = KellyStaking
    return namespace


def build_bettor(model: str) -> BaseBettor:
    r"""Build a betting model from a scikit-learn expression or a reference to your own.

    Args:
        model:
            A scikit-learn estimator written as a Python expression, with the library's bettors, its staking
            strategies and every scikit-learn estimator already in scope, as in
            `ClassifierBettor(LogisticRegression(C=1.0), stake=KellyStaking())`. Or a
            bettor you built in a file, named by where it lives, as in `models.py:BETTOR`.

    Returns:
        bettor:
            The betting model, ready to fit.

    Raises:
        BuildError:
            When the expression or the reference does not describe a bettor.

    Examples:
        >>> import pathlib
        >>> import tempfile
        >>> from sportsbet.evaluation import build_bettor
        >>> path = pathlib.Path(tempfile.mkdtemp()) / 'bettors.py'
        >>> _ = path.write_text(
        ...     'from sportsbet.evaluation import OddsComparisonBettor\nbettor = OddsComparisonBettor()'
        ... )
        >>> build_bettor(f'{path}:bettor')
        OddsComparisonBettor()
    """
    if ':' in model and '(' not in model:
        built = load_object(model)
    else:
        try:
            built = eval(model, _build_bettor_namespace())  # noqa: S307  # nosec B307  # a trusted model expression
        except Exception as error:
            msg = (
                f'`{model}` is not a model. Write it as a scikit-learn expression, as in '
                '`OddsComparisonBettor(alpha=0.05)`, or point to one with `models.py:BETTOR`.'
            )
            raise BuildError(msg) from error
    if not isinstance(built, BaseBettor):
        msg = f'`{model}` is not a bettor.'
        raise BuildError(msg)
    return built
