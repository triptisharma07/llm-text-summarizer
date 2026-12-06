\# LLM Text Summarizer



A command-line tool that generates short summaries of customer reviews using a pretrained transformer model (`sshleifer/distilbart-cnn-12-6`) from Hugging Face. The project also evaluates summary quality against reference summaries using ROUGE metrics.



\## Project Structure



\- `load\_model.py`: loads the summarization model and produces a test summary

\- `summarize\_text.py`: reads `input.txt` and summarizes it

\- `reviews.csv`: labeled examples with input text and reference summaries

\- `evaluate\_summaries.py`: scores the model's summaries with ROUGE and compression ratio

\- `compare\_settings.py`: compares different output length settings

\- `check\_setup.py`: verifies that the required libraries are installed



\## Setup



```bash

python -m venv venv

venv\\Scripts\\activate        # Windows PowerShell

source venv/bin/activate     # macOS or Linux

pip install -r requirements.txt

```



The first run downloads the model, which is about 1 to 2 GB, and caches it locally.



\## Usage



Summarize a text file:



```bash

python summarize\_text.py

```



Evaluate the summaries against the reference set:



```bash

python evaluate\_summaries.py

```



Compare output length settings:



```bash

python compare\_settings.py

```



\## Results



Evaluated on 4 labeled customer reviews with the default settings (`max\_length=60`, `min\_length=15`):



| Metric | Average |

|---|---|

| Compression ratio | 0.755 |

| ROUGE-1 F1 | 0.370 |

| ROUGE-2 F1 | 0.085 |

| ROUGE-L F1 | 0.269 |



The compression ratio is summary words divided by input words, so 0.755 means the summaries are about three-quarters the length of the original reviews. That is longer than a typical summary should be. Comparing output length settings showed that the 30-token setting produced shorter summaries with similar ROUGE-1 and ROUGE-L scores, but it cut some sentences off mid-way. The default setting was kept because it produces complete sentences. The evaluation uses only four examples, so these numbers are a preliminary check rather than a reliable benchmark.



\## Limitations



The model was fine-tuned on news articles from the CNN/DailyMail dataset, so it performs better on news-style text than on reviews. ROUGE measures word overlap, not meaning, so a summary can score well while missing an important point. The reference set is small and was written by hand, so the results should be treated as a preliminary evaluation. Inputs longer than about 1,000 tokens are truncated, and the summary covers only the beginning of the text. The summaries are not short enough: their average length is about 75 percent of the input, and the model sometimes drops negative points from reviews.





\## Possible Improvements



Expand the labeled dataset to 50 or more examples, compare this model with other summarization models, and add a human review rubric for factual accuracy and completene.

