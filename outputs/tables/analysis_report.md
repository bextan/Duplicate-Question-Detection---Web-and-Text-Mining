# Results & analysis

## Model comparison (test split)

| model               |    MAP | MAP 95% CI       |    MRR |    P@1 |    R@5 |   nDCG@10 |   precision |   recall |     F1 |   ROC-AUC |   PR-AUC |   threshold |
|:--------------------|-------:|:-----------------|-------:|-------:|-------:|----------:|------------:|---------:|-------:|----------:|---------:|------------:|
| TF-IDF              | 0.3615 | [0.3484, 0.3753] | 0.3761 | 0.2370 | 0.4751 |    0.4206 |      0.1303 |   0.2570 | 0.1729 |    0.6926 |   0.1028 |      0.5761 |
| MiniLM (pretrained) | 0.5083 | [0.4947, 0.5220] | 0.5240 | 0.3676 | 0.6796 |    0.5814 |      0.1909 |   0.3239 | 0.2402 |    0.8035 |   0.1616 |      0.8332 |
| MiniLM (fine-tuned) | 0.5242 | [0.5105, 0.5375] | 0.5393 | 0.3777 | 0.7091 |    0.5986 |      0.2003 |   0.3398 | 0.2521 |    0.8205 |   0.1723 |      0.8271 |

![](../figures/results_metric_comparison.png)

## Score separation: duplicates vs non-duplicates

| model               |   mean sim (duplicates) |   mean sim (non-dup) |   median sim (duplicates) |   median sim (non-dup) |   mean gap |   Cohen's d |   KS statistic |
|:--------------------|------------------------:|---------------------:|--------------------------:|-----------------------:|-----------:|------------:|---------------:|
| TF-IDF              |                   0.430 |                0.286 |                     0.396 |                  0.243 |      0.143 |       0.830 |          0.289 |
| MiniLM (pretrained) |                   0.759 |                0.570 |                     0.772 |                  0.581 |      0.189 |       1.087 |          0.459 |
| MiniLM (fine-tuned) |                   0.761 |                0.568 |                     0.772 |                  0.576 |      0.194 |       1.169 |          0.494 |

![](../figures/results_score_distributions.png)

![](../figures/results_pr_threshold_curves.png)

## Breakdowns (MAP)

### By language

| language   |   queries |   TF-IDF |   MiniLM (pretrained) |   MiniLM (fine-tuned) |
|:-----------|----------:|---------:|----------------------:|----------------------:|
| java       |       972 |    0.349 |                 0.501 |                 0.515 |
| javascript |      1013 |    0.380 |                 0.519 |                 0.527 |
| python     |      1003 |    0.354 |                 0.505 |                 0.531 |
| unknown    |         4 |    0.586 |                 0.307 |                 0.458 |

### By length bin

| length bin   |   queries |   TF-IDF |   MiniLM (pretrained) |   MiniLM (fine-tuned) |
|:-------------|----------:|---------:|----------------------:|----------------------:|
| 1-5 words    |       606 |    0.331 |                 0.493 |                 0.507 |
| 6-8          |      1045 |    0.366 |                 0.508 |                 0.519 |
| 9-11         |       817 |    0.364 |                 0.508 |                 0.522 |
| 12+          |       524 |    0.385 |                 0.527 |                 0.558 |

### By overlap bin

| overlap bin         |   queries |   TF-IDF |   MiniLM (pretrained) |   MiniLM (fine-tuned) |
|:--------------------|----------:|---------:|----------------------:|----------------------:|
| 0 (no shared token) |        11 |    0.041 |                 0.259 |                 0.272 |
| 0-0.2               |       459 |    0.129 |                 0.291 |                 0.306 |
| 0.2-0.4             |      1196 |    0.257 |                 0.437 |                 0.459 |
| >0.4                |      1326 |    0.539 |                 0.650 |                 0.661 |

![](../figures/results_breakdowns.png)

## Paired significance tests (per-query AP)

| A                   | B                   |   mean AP diff (B-A) |   B wins |   ties |   A wins |   Wilcoxon p-value |
|:--------------------|:--------------------|---------------------:|---------:|-------:|---------:|-------------------:|
| TF-IDF              | MiniLM (pretrained) |              0.1468  |     1736 |    521 |      735 |         2.876e-94  |
| TF-IDF              | MiniLM (fine-tuned) |              0.1627  |     1781 |    553 |      658 |         8.895e-116 |
| MiniLM (pretrained) | MiniLM (fine-tuned) |              0.01593 |      890 |   1469 |      633 |         9.212e-11  |

## Error analysis

Best model by MAP: **MiniLM (fine-tuned)** (threshold 0.827).

### Error counts

| model               |   false negatives | FN with no shared token   |   false positives | FP with Jaccard >= 0.4   |   queries whose duplicate is not top-1 |
|:--------------------|------------------:|:--------------------------|------------------:|:-------------------------|---------------------------------------:|
| TF-IDF              |              2576 | 0.5%                      |              5948 | 74.0%                    |                                   2298 |
| MiniLM (pretrained) |              2344 | 0.6%                      |              4759 | 74.8%                    |                                   1895 |
| MiniLM (fine-tuned) |              2289 | 0.6%                      |              4702 | 73.9%                    |                                   1865 |

### Hardest false negatives (MiniLM (fine-tuned)): true duplicates with the lowest similarity

| query                                                                                                 | candidate                                                                                                  |   score_minilm-ft |   rank_minilm-ft |   jaccard |
|:------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------|------------------:|-----------------:|----------:|
| Motive behind strict mode syntax error when deleting an unqualified identifier?                       | Deleting an object from a array in javascript                                                              |             0.243 |               16 |     0.091 |
| Avoiding overriding of superclass variables. Mangling or alternatives                                 | Python name mangling                                                                                       |             0.295 |               21 |     0.143 |
| Creating a Confidence Ellipses in a sccatterplot using matplotlib                                     | multidimensional confidence intervals                                                                      |             0.308 |               25 |     0.125 |
| Re-using same instance again webdriverJS                                                              | WebdriverJS Set viewport Size                                                                              |             0.322 |               23 |     0.167 |
| No marker displayed on the map in my route tracking activity with Google Play Services version 9.0.83 | Downgrading 9.0.83 Google Play Services manually to avoid DynamiteModule: Failed to load module descriptor |             0.326 |               20 |     0.304 |
| Tkinter IntVar returning PY_VAR0 instead of value                                                     | sqlite3.OperationalError: no such column: PY_VAR0                                                          |             0.330 |               30 |     0.091 |
| Backbone.js Memory Management, Rising DOM Node Count                                                  | PhoneGap Memory Management                                                                                 |             0.353 |               23 |     0.200 |
| import com.sun.image.codec.jpeg.*                                                                     | Sun's Java Package Naming Convention: sun vs. com.sun                                                      |             0.354 |               26 |     0.143 |
| Sun, Audio-player and Sound I/O                                                                       | How does one loop audio files in Java?                                                                     |             0.358 |               15 |     0.125 |
| Alternative to Mayavi for scientific 3d plotting                                                      | Does Mayavi "Font Size" text property work?                                                                |             0.359 |               30 |     0.091 |

### Hardest false positives (MiniLM (fine-tuned)): non-duplicates with the highest similarity

| query                                                 | candidate                                             |   score_minilm-ft |   rank_minilm-ft |   jaccard |
|:------------------------------------------------------|:------------------------------------------------------|------------------:|-----------------:|----------:|
| Singleton pattern in JavaScript                       | Singleton Pattern in Javascript                       |             1.000 |                1 |     1.000 |
| Uncaught ReferenceError: google is not defined        | Uncaught ReferenceError: google is not defined        |             1.000 |                2 |     1.000 |
| Uncaught ReferenceError: google is not defined        | Uncaught ReferenceError: google is not defined        |             1.000 |                2 |     1.000 |
| RuntimeError on windows trying python multiprocessing | RuntimeError on windows trying python multiprocessing |             1.000 |                1 |     1.000 |
| IOError: [Errno 2] No such file or directory          | IOError: [Errno 2] No such file or directory          |             1.000 |                1 |     1.000 |
| python valueerror : too many values to unpack         | Python ValueError: Too many values to unpack          |             1.000 |                2 |     1.000 |
| pygame.error: video system not initialized            | pygame.error: video system not initialized            |             1.000 |                2 |     1.000 |
| pygame.error: video system not initialized            | pygame.error: video system not initialized            |             1.000 |                2 |     1.000 |
| Python nested dict comprehension                      | Python nested dict comprehension                      |             1.000 |                1 |     1.000 |
| html5 canvas toDataURL returns blank image            | html5 canvas toDataURL returns blank image            |             1.000 |                1 |     1.000 |

### MiniLM (fine-tuned) beats TF-IDF (rank of the duplicate, lower is better)

| query                                                                       | candidate                                                                     |   jaccard |   rank_tfidf |   rank_minilm-ft |   rank gain |
|:----------------------------------------------------------------------------|:------------------------------------------------------------------------------|----------:|-------------:|-----------------:|------------:|
| Knockout ViewModel base class, Javascript inheritance                       | Knockout JS Model Inheritance                                                 |     0.250 |           30 |                1 |          29 |
| What is Angular.noop used for?                                              | Use of noop function in angularjs                                             |     0.143 |           30 |                1 |          29 |
| Why are lil_matrix and dok_matrix so slow compared to common dict of dicts? | How to read/traverse/slice Scipy sparse matrices (LIL, CSR, COO, DOK) faster? |     0.000 |           30 |                1 |          29 |
| Mercurial and hgweb on IIS 7.5 - python error                               | Unable to get Mercurial's hgweb.cgi working on IIS7                           |     0.067 |           30 |                1 |          29 |
| Why does new BigDecimal("0.0").stripTrailingZeros() have a scale of 1?      | Why doesn't BigDecimal.stripTrailingZeros() remove always all trailing zeros? |     0.154 |           30 |                1 |          29 |
| Why does Math.sin() delegate to StrictMath.sin()?                           | What's the difference between java.lang.Math and java.lang.StrictMath?        |     0.154 |           30 |                1 |          29 |
| Java SAXParser: Different between `localName` and `qName`                   | XML SAX: Explain result in `qName` and `localName` in one example XML file    |     0.182 |           30 |                1 |          29 |
| Overriding createToolTip() in a custom CellRenderer                         | Override createToolTip() method of JPanel in java swing                       |     0.111 |           30 |                1 |          29 |
| Find Time Differnce                                                         | Best way to calculate difference between two times in java?                   |     0.000 |           30 |                1 |          29 |
| Enumerations: Why? When?                                                    | When to use enumerations?                                                     |     0.500 |           30 |                1 |          29 |

### TF-IDF beats MiniLM (fine-tuned)

| query                                                                            | candidate                                                                               |   jaccard |   rank_tfidf |   rank_minilm-ft |   rank gain |
|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|----------:|-------------:|-----------------:|------------:|
| Java generics involving inheritance and this                                     | what the usefulness about Java generics involving inheritance and generics extends self |     0.571 |            1 |               27 |         -26 |
| Token pattern for n-gram in TfidfVectorizer in python                            | Fast n-gram calculation                                                                 |     0.143 |            3 |               26 |         -23 |
| Using XMLHttpRequest without CORS by modifying HTTP headers?                     | Modifying HTTP response headers in Firefox                                              |     0.375 |            3 |               25 |         -22 |
| How to add label values and error bars to a JFreeChart line chart?               | JFreeChart StackedXYAreaRenderer causes "crimp" in chart                                |     0.182 |            8 |               30 |         -22 |
| How to enable qtip2 in Piechart made by Plottable.js/D3.js                       | How to format number precision to two digit decimals in Plottable.js Piechart labels    |     0.286 |            4 |               25 |         -21 |
| Create all possible char combinations from an unknown amount of lists in python  | combinations between two lists?                                                         |     0.286 |            7 |               28 |         -21 |
| -Xms : Initial heap size or minimum heap size?                                   | Java Out of memory - Out of heap size                                                   |     0.286 |            6 |               26 |         -20 |
| How to change the main display of dropdown when an item is selected in bootstrap | Change the text of dropdown menu when an item is selected                               |     0.444 |            2 |               21 |         -19 |
| programmatically click Gmail's "show original" button in a chrome extension?     | Chrome extension - retrieving global variable from webpage                              |     0.182 |            8 |               27 |         -19 |
| Detect Chinese character in java                                                 | Add a space between every Chinese character                                             |     0.333 |            7 |               26 |         -19 |
