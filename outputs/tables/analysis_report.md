# Results & analysis

## Model comparison (test split)

| model               |    MAP | MAP 95% CI       |    MRR |    P@1 |    R@5 |   nDCG@10 |   precision |   recall |     F1 |   ROC-AUC |   PR-AUC |   threshold |
|:--------------------|-------:|:-----------------|-------:|-------:|-------:|----------:|------------:|---------:|-------:|----------:|---------:|------------:|
| TF-IDF              | 0.3615 | [0.3484, 0.3753] | 0.3761 | 0.2370 | 0.4751 |    0.4206 |      0.1303 |   0.2570 | 0.1729 |    0.6926 |   0.1028 |      0.5761 |
| MiniLM (pretrained) | 0.5083 | [0.4947, 0.5220] | 0.5240 | 0.3676 | 0.6796 |    0.5814 |      0.1909 |   0.3239 | 0.2402 |    0.8035 |   0.1616 |      0.8332 |

![](../figures/results_metric_comparison.png)

## Score separation: duplicates vs non-duplicates

| model               |   mean sim (duplicates) |   mean sim (non-dup) |   median sim (duplicates) |   median sim (non-dup) |   mean gap |   Cohen's d |   KS statistic |
|:--------------------|------------------------:|---------------------:|--------------------------:|-----------------------:|-----------:|------------:|---------------:|
| TF-IDF              |                   0.430 |                0.286 |                     0.396 |                  0.243 |      0.143 |       0.830 |          0.289 |
| MiniLM (pretrained) |                   0.759 |                0.570 |                     0.772 |                  0.581 |      0.189 |       1.087 |          0.459 |

![](../figures/results_score_distributions.png)

![](../figures/results_pr_threshold_curves.png)

## Breakdowns (MAP)

### By language

| language   |   queries |   TF-IDF |   MiniLM (pretrained) |
|:-----------|----------:|---------:|----------------------:|
| java       |       972 |    0.349 |                 0.501 |
| javascript |      1013 |    0.380 |                 0.519 |
| python     |      1003 |    0.354 |                 0.505 |
| unknown    |         4 |    0.586 |                 0.307 |

### By length bin

| length bin   |   queries |   TF-IDF |   MiniLM (pretrained) |
|:-------------|----------:|---------:|----------------------:|
| 1-5 words    |       606 |    0.331 |                 0.493 |
| 6-8          |      1045 |    0.366 |                 0.508 |
| 9-11         |       817 |    0.364 |                 0.508 |
| 12+          |       524 |    0.385 |                 0.527 |

### By overlap bin

| overlap bin         |   queries |   TF-IDF |   MiniLM (pretrained) |
|:--------------------|----------:|---------:|----------------------:|
| 0 (no shared token) |        11 |    0.041 |                 0.259 |
| 0-0.2               |       459 |    0.129 |                 0.291 |
| 0.2-0.4             |      1196 |    0.257 |                 0.437 |
| >0.4                |      1326 |    0.539 |                 0.650 |

![](../figures/results_breakdowns.png)

## Paired significance tests (per-query AP)

| A      | B                   |   mean AP diff (B-A) |   B wins |   ties |   A wins |   Wilcoxon p-value |
|:-------|:--------------------|---------------------:|---------:|-------:|---------:|-------------------:|
| TF-IDF | MiniLM (pretrained) |               0.1468 |     1736 |    521 |      735 |          2.876e-94 |

## Error analysis

Best model by MAP: **MiniLM (pretrained)** (threshold 0.833).

### Error counts

| model               |   false negatives | FN with no shared token   |   false positives | FP with Jaccard >= 0.4   |   queries whose duplicate is not top-1 |
|:--------------------|------------------:|:--------------------------|------------------:|:-------------------------|---------------------------------------:|
| TF-IDF              |              2576 | 0.5%                      |              5948 | 74.0%                    |                                   2298 |
| MiniLM (pretrained) |              2344 | 0.6%                      |              4759 | 74.8%                    |                                   1895 |

### Hardest false negatives (MiniLM (pretrained)): true duplicates with the lowest similarity

| query                                                                               | candidate                                                                   |   score_minilm |   rank_minilm |   jaccard |
|:------------------------------------------------------------------------------------|:----------------------------------------------------------------------------|---------------:|--------------:|----------:|
| Avoiding overriding of superclass variables. Mangling or alternatives               | Python name mangling                                                        |          0.128 |            26 |     0.143 |
| Motive behind strict mode syntax error when deleting an unqualified identifier?     | Deleting an object from a array in javascript                               |          0.177 |            19 |     0.091 |
| python bug with __le__, __ge__?                                                     | Why are (lt, gt) and (le, ge) reflections instead of (lt, ge) and (le, gt)? |          0.258 |            24 |     0.000 |
| Creating a Confidence Ellipses in a sccatterplot using matplotlib                   | multidimensional confidence intervals                                       |          0.280 |            24 |     0.125 |
| Alternative to Mayavi for scientific 3d plotting                                    | Does Mayavi "Font Size" text property work?                                 |          0.299 |            30 |     0.091 |
| Tkinter IntVar returning PY_VAR0 instead of value                                   | sqlite3.OperationalError: no such column: PY_VAR0                           |          0.309 |            30 |     0.091 |
| Best-of-breed JavaScript datatable widget/library                                   | filering PrimeUI datatable                                                  |          0.309 |            28 |     0.125 |
| import com.sun.image.codec.jpeg.*                                                   | Sun's Java Package Naming Convention: sun vs. com.sun                       |          0.337 |            28 |     0.143 |
| Automatically stop "tail -f catalina.out" when exception found or server is running | Understanding the "tail -f in python"                                       |          0.343 |            11 |     0.100 |
| mlock a variable in python                                                          | Prevent RAM from paging to swap area (mlock)                                |          0.344 |            26 |     0.125 |

### Hardest false positives (MiniLM (pretrained)): non-duplicates with the highest similarity

| query                                                         | candidate                                                     |   score_minilm |   rank_minilm |   jaccard |
|:--------------------------------------------------------------|:--------------------------------------------------------------|---------------:|--------------:|----------:|
| Uncaught ReferenceError: google is not defined                | Uncaught ReferenceError: google is not defined                |          1.000 |             2 |     1.000 |
| Uncaught ReferenceError: google is not defined                | Uncaught ReferenceError: google is not defined                |          1.000 |             2 |     1.000 |
| python valueerror : too many values to unpack                 | Python ValueError: Too many values to unpack                  |          1.000 |             2 |     1.000 |
| pygame.error: video system not initialized                    | pygame.error: video system not initialized                    |          1.000 |             2 |     1.000 |
| pygame.error: video system not initialized                    | pygame.error: video system not initialized                    |          1.000 |             2 |     1.000 |
| Python nested dict comprehension                              | Python nested dict comprehension                              |          1.000 |             1 |     1.000 |
| html5 canvas toDataURL returns blank image                    | html5 canvas toDataURL returns blank image                    |          1.000 |             1 |     1.000 |
| RuntimeError on windows trying python multiprocessing         | RuntimeError on windows trying python multiprocessing         |          1.000 |             1 |     1.000 |
| python RuntimeError: dictionary changed size during iteration | Python RuntimeError: dictionary changed size during iteration |          1.000 |             1 |     1.000 |
| IOError: [Errno 2] No such file or directory                  | IOError: [Errno 2] No such file or directory                  |          1.000 |             1 |     1.000 |

### MiniLM (pretrained) beats TF-IDF (rank of the duplicate, lower is better)

| query                                                                       | candidate                                                                     |   jaccard |   rank_tfidf |   rank_minilm |   rank gain |
|:----------------------------------------------------------------------------|:------------------------------------------------------------------------------|----------:|-------------:|--------------:|------------:|
| Knockout ViewModel base class, Javascript inheritance                       | Knockout JS Model Inheritance                                                 |     0.250 |           30 |             1 |          29 |
| Why is EventListenerList traversed backwards in fireFooXXX()?               | EventListenerList firing order                                                |     0.167 |           30 |             1 |          29 |
| What is Angular.noop used for?                                              | Use of noop function in angularjs                                             |     0.143 |           30 |             1 |          29 |
| Make repeated scrollBy smoother like jQuery's animate scrollTop             | Animated javascript scrollBy                                                  |     0.100 |           30 |             1 |          29 |
| Why are lil_matrix and dok_matrix so slow compared to common dict of dicts? | How to read/traverse/slice Scipy sparse matrices (LIL, CSR, COO, DOK) faster? |     0.000 |           30 |             1 |          29 |
| Python26, Win32, ZBar - ImportError: DLL load failed                        | Installing Zbar in Windows for Python 2.6.6                                   |     0.077 |           30 |             1 |          29 |
| Mercurial and hgweb on IIS 7.5 - python error                               | Unable to get Mercurial's hgweb.cgi working on IIS7                           |     0.067 |           30 |             1 |          29 |
| Why does new BigDecimal("0.0").stripTrailingZeros() have a scale of 1?      | Why doesn't BigDecimal.stripTrailingZeros() remove always all trailing zeros? |     0.154 |           30 |             1 |          29 |
| XMLStreamWriter writeCharacters without escaping                            | How to write unescaped XML to XMLStreamWriter?                                |     0.167 |           30 |             1 |          29 |
| Java SAXParser: Different between `localName` and `qName`                   | XML SAX: Explain result in `qName` and `localName` in one example XML file    |     0.182 |           30 |             1 |          29 |

### TF-IDF beats MiniLM (pretrained)

| query                                                                           | candidate                                                                               |   jaccard |   rank_tfidf |   rank_minilm |   rank gain |
|:--------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|----------:|-------------:|--------------:|------------:|
| Java generics involving inheritance and this                                    | what the usefulness about Java generics involving inheritance and generics extends self |     0.571 |            1 |            27 |         -26 |
| Best-of-breed JavaScript datatable widget/library                               | filering PrimeUI datatable                                                              |     0.125 |            4 |            28 |         -24 |
| Rails - Calling CoffeeScript from JavaScript                                    | Calling coffeescript functions from console                                             |     0.333 |            3 |            27 |         -24 |
| In JavaScript, eval(010) returns 8                                              | How to convert a number 010 to a string "010"                                           |     0.125 |            7 |            30 |         -23 |
| new pythonic style for shared axes square subplots in matplotlib?               | Pyplot: Shared axes and no space between subplots                                       |     0.273 |            5 |            28 |         -23 |
| how to split column of tuples in pandas dataframe?                              | Pandas: plot a dataframe containing a column of tuples                                  |     0.571 |            3 |            26 |         -23 |
| Javascript camelCase to Regular Form                                            | Regular Expression: Convert a numeric string from camelCase to regular                  |     0.250 |            1 |            23 |         -22 |
| Token pattern for n-gram in TfidfVectorizer in python                           | Fast n-gram calculation                                                                 |     0.143 |            3 |            25 |         -22 |
| What does i=i mean, when creating a lambda in python?                           | Creating lambda inside a loop                                                           |     0.286 |            2 |            24 |         -22 |
| Create all possible char combinations from an unknown amount of lists in python | combinations between two lists?                                                         |     0.286 |            7 |            29 |         -22 |
