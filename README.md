# Subword Segmental Language Modelling for Nguni Languages

Paper: Subword Segmental Language Modelling for Nguni Languages

Francois Meyer and Jan Buys, Findings of EMNLP 2022

Train subword segmental language models (SSLMs) - language models that learn how to segment words while being trained for autoregressive language modelling.

Evaluate trained SSLMs on intrinsic language modelling performance (BPC) and as unsupervised morphological segmenters.

The datasets and models produced for this paper are publicly available:
* [Nguni language modelling datasets](https://drive.google.com/file/d/1be7y9LWIpDkx2UTe7xYTkZ0TWi3VQ3LQ/view?usp=sharing) - train/validation/test splits for isiXhosa, isiZulu, isiNdebele, and Siswati.
* [Trained Nguni subword segmental language models](https://drive.google.com/file/d/1UeifY5ttCaygCYWVqe21TE8wYkvqYqyR/view?usp=sharing)

### Dependencies (Python) ###

* NumPy
* PyTorch
* Torchtext
* tqdm
* NLTK

### Citation

```bibtex
@inproceedings{meyer-buys-2022-subword,
    title = "Subword Segmental Language Modelling for Nguni Languages",
    author = "Meyer, Francois  and
      Buys, Jan",
    editor = "Goldberg, Yoav  and
      Kozareva, Zornitsa  and
      Zhang, Yue",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2022",
    month = dec,
    year = "2022",
    address = "Abu Dhabi, United Arab Emirates",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.findings-emnlp.494/",
    doi = "10.18653/v1/2022.findings-emnlp.494",
    pages = "6636--6649",
    abstract = "Subwords have become the standard units of text in NLP, enabling efficient open-vocabulary models. With algorithms like byte-pair encoding (BPE), subword segmentation is viewed as a preprocessing step applied to the corpus before training. This can lead to sub-optimal segmentations for low-resource languages with complex morphologies. We propose a subword segmental language model (SSLM) that learns how to segment words while being trained for autoregressive language modelling. By unifying subword segmentation and language modelling, our model learns subwords that optimise LM performance. We train our model on the 4 Nguni languages of South Africa. These are low-resource agglutinative languages, so subword information is critical. As an LM, SSLM outperforms existing approaches such as BPE-based models on average across the 4 languages. Furthermore, it outperforms standard subword segmenters on unsupervised morphological segmentation. We also train our model as a word-level sequence model, resulting in an unsupervised morphological segmenter that outperforms existing methods by a large margin for all 4 languages. Our results show that learning subword segmentation is an effective alternative to existing subword segmenters, enabling the model to discover morpheme-like subwords that improve its LM capabilities."
}
```
