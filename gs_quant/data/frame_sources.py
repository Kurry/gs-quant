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

import datetime as dt
from enum import Enum
from typing import Union

import numpy as np
import pandas as pd

from gs_quant.target.risk_models import RiskModelDataMeasure as Measure


class FrameRiskModelSource:
    """
    Serves factor risk model data from DataFrames, without a GsSession. Assign it to `RiskModel.data_source` or pass it
    to `Factor`.

    :param factor_returns: daily factor returns, indexed by date, one column per factor name
    :param exposures: factor exposure of each asset, indexed by asset identifier, one column per factor name
    :param window: number of past rows used for each date's covariance and volatility. A date with fewer rows, or with a
                   missing return inside the window, is left out instead of being estimated from less data
    """

    def __init__(self, factor_returns: pd.DataFrame, exposures: pd.DataFrame = None, window: int = 60):
        if window < 2:
            raise ValueError('The window needs at least two rows')
        returns = factor_returns.copy()
        returns.index = pd.DatetimeIndex(returns.index).date
        if not returns.index.is_unique or not returns.index.is_monotonic_increasing:
            raise ValueError('Factor returns need one row per date, in date order')
        if exposures is not None and set(exposures.columns) != set(returns.columns):
            raise ValueError('Exposures and returns must cover the same factors')
        self._returns = returns
        self._exposures = None if exposures is None else exposures[list(returns.columns)]
        self._window = window

    def get_risk_model_dates(self, model_id: str, start_date: dt.date = None, end_date: dt.date = None, **_) -> list:
        complete = self._returns.notna().all(axis=1).rolling(self._window).sum() == self._window
        return [
            day.isoformat()
            for day in self._returns.index[complete]
            if (start_date is None or day >= start_date) and (end_date is None or day <= end_date)
        ]

    def get_risk_model_factor_data(
        self,
        model_id: str,
        start_date: dt.date = None,
        end_date: dt.date = None,
        identifiers: list = None,
        include_performance_curve: bool = False,
        factor_categories: list = None,
        names: list = None,
    ) -> list:
        return [
            {'identifier': name, 'name': name, 'type': 'Factor'}
            for name in self._returns.columns
            if (not identifiers or name in identifiers) and (not names or name in names)
        ]

    def get_risk_model_data(
        self,
        model_id: str,
        start_date: dt.date,
        end_date: dt.date = None,
        assets=None,
        measures: list = None,
        factors: list = None,
        **_,
    ) -> dict:
        measures = set(measures or [])
        supported = {
            Measure.Factor_Id,
            Measure.Factor_Name,
            Measure.Factor_Return,
            Measure.Factor_Volatility,
            Measure.Covariance_Matrix,
            Measure.Universe_Factor_Exposure,
            Measure.Asset_Universe,
        }
        if measures - supported:
            names = ', '.join(sorted(measure.value for measure in measures - supported))
            raise NotImplementedError(f'This data source has no {names}')
        names = [name for name in self._returns.columns if not factors or name in factors]
        unknown = set(factors or []) - set(names)
        if unknown:
            raise ValueError(f'Unknown factors: {", ".join(sorted(unknown))}')
        results = []
        for day in self.get_risk_model_dates(model_id, start_date, end_date):
            place = self._returns.index.get_loc(dt.date.fromisoformat(day))
            past = self._returns[names].iloc[place - self._window + 1 : place + 1]
            row = {'date': day, 'factorData': [{'factorId': name, 'factorName': name} for name in names]}
            if Measure.Factor_Return in measures:
                for factor in row['factorData']:
                    factor['factorReturn'] = float(past[factor['factorName']].iloc[-1])
            if Measure.Factor_Volatility in measures:
                row['factorVolatility'] = past.std().to_dict()
            if Measure.Covariance_Matrix in measures:
                row['covarianceMatrix'] = np.atleast_2d(np.cov(past.to_numpy(), rowvar=False)).tolist()
            if Measure.Universe_Factor_Exposure in measures:
                row['assetData'] = self._asset_data(assets, names)
            results.append(row)
        return {'totalResults': len(results), 'missingDates': [], 'results': results}

    def _asset_data(self, assets, names: list) -> dict:
        if self._exposures is None:
            raise ValueError('This data source has no asset exposures')
        wanted = list(getattr(assets, 'universe', None) or self._exposures.index)
        known = self._exposures.reindex([asset for asset in wanted if asset in self._exposures.index])[names]
        return {'universe': list(known.index), 'factorExposure': known.to_dict('records')}


class FrameScreenSource:
    """
    Applies screen filters to a DataFrame with one row per instrument, without a GsSession. Pass it to
    `Screen(filters={...}, data_source=...)`, where each filter is named after a column.

    A row with a missing value in a filtered column never matches.
    """

    def __init__(self, instruments: pd.DataFrame):
        self._instruments = instruments

    def screen(self, filters: dict) -> list:
        # Imported here because gs_quant.markets imports gs_quant.data
        from gs_quant.markets.screens import CheckboxFilter, CheckboxType, RangeFilter

        if not isinstance(filters, dict) or not filters:
            raise ValueError('Give at least one filter, named after a column')
        keep = pd.Series(True, index=self._instruments.index)
        for name, condition in filters.items():
            if name not in self._instruments:
                raise ValueError(f'There is no column called {name}')
            column = self._instruments[name]
            keep &= column.notna()
            if isinstance(condition, RangeFilter):
                if condition.min is not None:
                    keep &= column >= condition.min
                if condition.max is not None:
                    keep &= column <= condition.max
            elif isinstance(condition, CheckboxFilter):
                if not condition.selections or condition.checkbox_type is None:
                    raise ValueError(f'The {name} filter needs a type and at least one selection')
                inside = column.isin([self._plain(choice) for choice in condition.selections])
                keep &= inside if condition.checkbox_type == CheckboxType.INCLUDE else ~inside
            else:
                raise ValueError(f'The {name} filter must be a RangeFilter or a CheckboxFilter')
        return self._instruments[keep].to_dict('records')

    @staticmethod
    def _plain(choice: Union[Enum, str]):
        return choice.value if isinstance(choice, Enum) else choice
