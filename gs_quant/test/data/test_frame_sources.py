"""
Copyright 2026 the Kurry/gs-quant contributors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.

Added 2026-12-19 in the Kurry/gs-quant fork. Not part of Goldman Sachs' release.
"""


import numpy as np
import pandas as pd
import pytest

from gs_quant.data.frame_sources import FrameRiskModelSource, FrameScreenSource
from gs_quant.markets.factor import Factor
from gs_quant.markets.screens import CheckboxFilter, CheckboxType, RangeFilter, Screen
from gs_quant.models.risk_model import FactorRiskModel
from gs_quant.target.risk_models import (
    RiskModelCoverage,
    RiskModelDataAssetsRequest,
    RiskModelTerm,
    RiskModelUniverseIdentifier,
    RiskModelUniverseIdentifierRequest,
)

DAYS = pd.bdate_range('2024-01-01', periods=10)
START, END = DAYS[0].date(), DAYS[-1].date()


@pytest.fixture
def returns():
    values = np.random.default_rng(0).normal(0, 0.01, (10, 2))
    return pd.DataFrame(values, index=DAYS, columns=['Growth', 'Value'])


@pytest.fixture
def model(returns):
    exposures = pd.DataFrame({'Growth': [1.0, 0.5], 'Value': [0.0, 2.0]}, index=['AAA', 'BBB'])
    found = FactorRiskModel(
        'LOCAL',
        'Local model',
        RiskModelCoverage.Country,
        RiskModelTerm.Short,
        RiskModelUniverseIdentifier.bbid,
        'local',
        1.0,
    )
    found.data_source = FrameRiskModelSource(returns, exposures, window=5)
    return found


def test_factor_reads_the_frame(model, returns):
    factor = model.get_factor('Growth')
    expected = returns['Growth'].rolling(5).std().dropna() * np.sqrt(252)
    np.testing.assert_allclose(factor.volatility(START, END)['Growth'], expected)
    np.testing.assert_allclose(factor.returns(START, END)['return'], returns['Growth'].iloc[4:])
    correlation = factor.correlation(model.get_factor('Value'), START, END)
    expected = returns['Growth'].rolling(5).corr(returns['Value']).dropna()
    np.testing.assert_allclose(correlation['correlation'], expected)
    np.testing.assert_allclose(factor.variance(START, END)['variance'], factor.volatility(START, END)['Growth'] ** 2)


def test_risk_model_exposures(model):
    assets = RiskModelDataAssetsRequest(RiskModelUniverseIdentifierRequest.bbid, ('BBB',))
    found = model.get_universe_factor_exposure(START, END, assets=assets)
    assert found.loc['BBB'].iloc[0].to_dict() == {'Growth': 0.5, 'Value': 2.0}


def test_later_returns_do_not_change_earlier_values(returns):
    changed = returns.copy()
    changed.iloc[7:] *= 100
    first, second = (
        Factor('LOCAL', 'Growth', 'Factor', 'Growth', data_source=FrameRiskModelSource(frame, window=5))
        for frame in (returns, changed)
    )
    until = DAYS[6].date()
    pd.testing.assert_frame_equal(first.volatility(START, until), second.volatility(START, until))


def test_a_missing_return_is_left_out(returns):
    returns.iloc[5, 0] = np.nan
    source = FrameRiskModelSource(returns, window=5)
    assert source.get_risk_model_dates('LOCAL') == [DAYS[4].date().isoformat()]


def test_unsupported_requests_are_refused(model, returns):
    with pytest.raises(NotImplementedError, match='Specific Risk'):
        model.get_specific_risk(START, END)
    with pytest.raises(ValueError, match='one row per date'):
        FrameRiskModelSource(returns.iloc[::-1])


def test_screen_filters_a_frame():
    frame = pd.DataFrame(
        {
            'name': ['AAA', 'BBB', 'CCC', 'DDD'],
            'minutes_left': [10, 45, 20, None],
            'kind': ['call', 'call', 'put', 'call'],
        }
    )
    filters = {
        'minutes_left': RangeFilter(max_=30),
        'kind': CheckboxFilter(CheckboxType.INCLUDE, ('call',)),
    }
    found = Screen(filters=filters, data_source=FrameScreenSource(frame)).calculate()
    assert [row['name'] for row in found['results']] == ['AAA']
    nothing = {'minutes_left': RangeFilter(max_=1)}
    assert Screen(filters=nothing, data_source=FrameScreenSource(frame)).calculate().empty
    with pytest.raises(ValueError, match='no column called price'):
        Screen(filters={'price': RangeFilter(1, 2)}, data_source=FrameScreenSource(frame)).calculate()
