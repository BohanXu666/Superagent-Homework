import math
import re
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

_KEYWORDS = [
    'you', 'your', 'we', 'our', 'this', 'that', 'how', 'why', 'what',
    'new', 'best', 'more', 'most', 'less', 'can', 'will', 'should',
    'people', 'world', 'life', 'woman', 'women', 'man', 'men', 'kid',
    'kids', 'parent', 'parents', 'love', 'hate', 'die', 'dead', 'kill',
    'sex', 'money', 'health', 'food', 'time', 'day', 'year'
]

def _headline_features(text):
    s = str(text)
    n = max(len(s), 1)
    words = re.findall(r'[A-Za-z0-9]+', s)
    nw = max(len(words), 1)
    lower = s.lower()
    lw = re.findall(r'[a-z]+', lower)

    def lc(ch):
        return math.log1p(float(s.count(ch)))

    long_ratio = sum(1 for w in words if len(w) >= 8) / float(nw)
    mean_wlen = sum(len(w) for w in words) / float(nw) if words else 0.0
    upper_count = sum(1 for c in s if c.isupper())
    digit_count = sum(1 for c in s if c.isdigit())
    st = s.strip()
    lst = st.lower()

    feats = [
        math.log1p(len(s)),
        math.log1p(len(words)),
        mean_wlen,
        long_ratio,
        math.log1p(float(digit_count)),
        digit_count / float(n),
        math.log1p(float(upper_count)),
        upper_count / float(n),
        lc('!'), lc('?'), lc(':'), lc(';'), lc('-'),
        lc(','), lc('.'), lc('%'), lc('&'), lc('/'),
        float(st.endswith('?')),
        float(st[:1].isdigit()),
        float(lst.startswith('the ')),
        float(lst.startswith('how ')),
        float(lst.startswith('why ')),
        float(lst.startswith('what ')),
        float(lst.startswith('this ')),
        float(lst.startswith('you ')),
        float(lst.startswith('we ')),
        float(lst.startswith('our ')),
    ]

    for w in _KEYWORDS:
        feats.append(float(lw.count(w)) / float(nw))

    return np.asarray(feats, dtype=np.float64)

class PairwiseTextStyleLogistic:
    def __init__(self, seed=0, C=0.5):
        self.seed = seed
        self.C = C

    def _hand_matrix(self, A, B, fit_scale=False):
        FA = np.vstack([_headline_features(s) for s in A])
        FB = np.vstack([_headline_features(s) for s in B])
        D = FA - FB
        if fit_scale:
            scale = D.std(axis=0)
            scale = np.maximum(scale, 0.02)
            self.hand_scale_ = scale
        else:
            scale = self.hand_scale_
        D = D / scale
        return sparse.csr_matrix(D)

    def _build_matrix(self, X, fit=False):
        A = X['headline_A'].astype(str).to_numpy()
        B = X['headline_B'].astype(str).to_numpy()

        if fit:
            both = np.concatenate([A, B])
            self.word_vec_ = TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=25000,
                sublinear_tf=True, strip_accents='unicode', dtype=np.float32
            )
            self.word_vec_.fit(both)
            self.char_vec_ = TfidfVectorizer(
                analyzer='char_wb', ngram_range=(2, 5), min_df=4,
                max_features=30000, sublinear_tf=True,
                strip_accents='unicode', dtype=np.float32
            )
            self.char_vec_.fit(both)

        Aw = self.word_vec_.transform(A)
        Bw = self.word_vec_.transform(B)
        Dw = Aw - Bw

        Ac = self.char_vec_.transform(A)
        Bc = self.char_vec_.transform(B)
        Dc = Ac - Bc

        Dh = self._hand_matrix(A, B, fit_scale=fit)
        return sparse.hstack([Dw, Dc, Dh], format='csr')

    def fit(self, X, y):
        Xmat = self._build_matrix(X, fit=True)
        self.model_ = LogisticRegression(
            C=self.C, solver='liblinear', max_iter=3000,
            tol=1e-3, random_state=self.seed, fit_intercept=True
        )
        self.model_.fit(Xmat, np.asarray(y))
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        Xmat = self._build_matrix(X, fit=False)
        return self.model_.predict(Xmat)

    def predict_proba(self, X):
        Xmat = self._build_matrix(X, fit=False)
        return self.model_.predict_proba(Xmat)

def fit(X_train, y_train, task_spec, seed):
    model = PairwiseTextStyleLogistic(seed=seed, C=0.5)
    return model.fit(X_train, y_train)
