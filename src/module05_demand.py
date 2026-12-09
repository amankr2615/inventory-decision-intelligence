"""Causal demand alignment and frozen Module 03 inference."""
import json
import numpy as np
import pandas as pd

KEYS = ['sku_id', 'origin_day', 'target_day']


def align(frame, forecasts):
    """Select latest eligible forecast for each decision key."""
    f = forecasts.rename(columns={'LightGBM_corrected': 'expected_demand'}).copy()
    f['forecast_cutoff'] = f.origin - 1
    c = frame[KEYS].merge(f.drop(columns='origin'), on=['sku_id', 'target_day'])
    c = c.loc[c.forecast_cutoff <= c.origin_day]
    c = c.sort_values('forecast_cutoff').drop_duplicates(KEYS, keep='last')
    return frame.merge(c, on=KEYS, how='left', validate='one_to_one')


class FrozenDemand:
    """Reproduce notebook features, with explicit future covariate scenarios."""
    def __init__(self, panel, model_dir):
        import lightgbm as lgb
        panel = panel.sort_values(['sku_id', 'day_index'])
        self.ids = panel.sku_id.unique()
        self.n = len(self.ids)
        self.t = panel.day_index.nunique()
        assert not panel.duplicated(['sku_id', 'day_index']).any()
        assert np.array_equal(panel.day_index.to_numpy().reshape(self.n, self.t),
                              np.broadcast_to(np.arange(self.t), (self.n, self.t)))
        def matrix(name):
            return panel[name].to_numpy().reshape(self.n, self.t)
        self.sales = np.maximum(matrix('pos_sales').astype(np.float32), 0)
        self.book = matrix('book_inventory').astype(np.float32)
        self.price = matrix('sell_price').astype(np.float32)
        offered = matrix('item_offered').astype(bool)
        self.category = pd.Categorical(matrix('category')[:, 0]).codes
        self.abc = pd.Categorical(matrix('abc_class')[:, 0]).codes
        self.risk = np.zeros_like(offered)
        streak = np.zeros(self.n, dtype=int)
        for t in range(self.t):
            start = max(0, t-28)
            valid = offered[:, start:t] & ~self.risk[:, start:t]
            denom = valid.sum(axis=1)
            mean = np.divide((self.sales[:, start:t]*valid).sum(axis=1), denom,
                             out=np.zeros(self.n, dtype=np.float32), where=denom>0)
            streak = np.where(self.sales[:, t]==0, streak+1, 0)
            self.risk[:, t] = offered[:, t] & (self.sales[:, t]==0) & ((self.book[:, t]<=0) | ((streak>=3)&(mean>=1)))
        self.calendar = {}
        for col in ['weekday','month','has_event','snap_CA','promotion_proxy','price_missing']:
            a = matrix(col)
            if a.dtype.kind not in 'biuf':
                s = pd.Series(a.ravel()).astype('string').str.strip().str.lower()
                mapping = {'true':1,'false':0,'yes':1,'no':0}
                if col == 'weekday':
                    mapping = dict(zip(['monday','tuesday','wednesday','thursday','friday','saturday','sunday'], range(7)))
                elif col == 'month':
                    import calendar
                    mapping = {v.lower():i for i,v in enumerate(calendar.month_name) if i}
                a = s.map(mapping).fillna(pd.to_numeric(s, errors='coerce')).to_numpy(dtype=np.float32).reshape(self.n,self.t)
            self.calendar[col] = a.astype(np.float32)
        self.last_date = pd.Timestamp(panel.date.max())
        self.features = json.loads((model_dir/'features.json').read_text())
        self.model = lgb.Booster(model_file=str(model_dir/'corrected.txt'))
        assert self.model.feature_name() == self.features

    def predict(self, keys):
        blocks = []
        for (cutoff, target), group in keys.groupby(['origin_day','target_day']):
            o, t = int(cutoff)+1, int(target)
            h = t-o+1
            assert 1 <= h <= 14 and 56 <= o <= self.t
            s = self.sales
            hist = {f'lag_{k}':s[:,o-k] for k in (1,2,7,14,28)}
            for w in (7,14,28,56):
                a = s[:,o-w:o]
                hist.update({f'mean_{w}':a.mean(axis=1),f'std_{w}':a.std(axis=1),f'zero_{w}':(a==0).mean(axis=1)})
            hist.update(book_lag1=self.book[:,o-1],risk_rate_28=self.risk[:,o-28:o].mean(axis=1),category_code=self.category,abc_code=self.abc)
            if t < self.t:
                price = self.price[:,t]
                cal = {k:v[:,t] for k,v in self.calendar.items()}
            else:
                # No future realised prices or promotions are accessed.
                date = self.last_date + pd.Timedelta(days=t-self.t+1)
                price = self.price[:,o-1]
                cal = dict(weekday=date.weekday(),month=date.month,has_event=0,snap_CA=0,promotion_proxy=0,price_missing=self.calendar['price_missing'][:,o-1])
            x = pd.DataFrame(dict(horizon=h,**hist,price=price,price_ratio=price/np.maximum(self.price[:,o-1],.01),**cal)).astype(np.float32)
            assert set(x.columns)==set(self.features)
            assert np.isfinite(x.to_numpy()).all()
            pred = np.maximum(self.model.predict(x[self.features],num_threads=4),0)
            block = pd.DataFrame(dict(sku_id=self.ids,origin_day=cutoff,target_day=target,expected_demand=pred))
            blocks.append(group[KEYS].merge(block,on=KEYS,validate='one_to_one'))
        return pd.concat(blocks,ignore_index=True)
