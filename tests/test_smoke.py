import pandas as pd
import pytest

from sleepwise.config import (
    PROJECT_NAME,
    RANDOM_STATE,
    TEST_SIZE
)

from sleepwise.data.validation import (
    validate_dataframe
)


def test_project_configuration():

    assert PROJECT_NAME == "SLEEPWISE AI"
    assert RANDOM_STATE == 42
    assert 0 < TEST_SIZE < 1


def test_dataframe_validation():

    df = pd.DataFrame({
        "Age": [25, 30, 40],
        "Sleep Duration": [7.0, 6.5, 8.0]
    })

    result = validate_dataframe(
        df,
        ["Age", "Sleep Duration"]
    )

    assert result["valid"] is True
    assert result["rows"] == 3


def test_missing_column_detection():

    df = pd.DataFrame({
        "Age": [25, 30]
    })

    with pytest.raises(ValueError):
        validate_dataframe(
            df,
            ["Age", "Sleep Duration"]
        )