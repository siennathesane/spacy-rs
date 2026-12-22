"""E2E fixture: run the REAL ru_core_news_sm / uk_core_news_sm pipelines in
Python and dump per-token (text, pos_, morph, lemma_) for a set of sentences.
The Rust differential reads this and checks
PymorphyAnalyzer::pymorphy3_lemmatize_candidates(text, pos, morph)[0]
== lemma_ — the exact computation the pipeline lemmatizer performs
(Lemmatizer.__call__ assigns lemmatize(token)[0], overwrite=False with
lemmas unset).

Version pins asserted.
"""

import importlib.metadata
import json
import sys
from pathlib import Path

import ru_core_news_sm
import uk_core_news_sm
import spacy

assert importlib.metadata.version("pymorphy3") == "2.0.6"
assert spacy.__version__ == "3.8.21"
assert importlib.metadata.version("ru-core-news-sm") == "3.8.0"

RU_TEXTS = [
    "Московский городской суд в четверг отложил заседание по делу бывшего "
    "главы региона на 15 января.",
    "По данным издания, компания планировала увеличить производство "
    "интернет-магазинов на 12,5%, но проект не был завершён.",
    "«Мы видим, что это очень важный вопрос», — сказал он на пресс-конференции.",
    "Президент подписал указ о награждении работников культуры.",
    "Кот сидел на окне и смотрел, как идёт дождь.",
    "Она сказала мне, что была в Москве и видела Красную площадь.",
    "Международные санкции оказали сильное влияние на экономику страны.",
    "III съезд народных депутатов принял конституцию.",
    "Псевдонаучные теории не выдерживают критики учёных.",
    "Что-то случилось, но никто не знал, что именно произошло.",
    "3,5 миллиона рублей были перечислены на счёт фонда.",
    "По-настоящему красивые места находятся далеко от города.",
    "Смотри-ка, кто пришёл! — воскликнул ребёнок.",
    "Глава министерства сообщил о новых назначениях в правительстве.",
    "два друга шли по улице и разговаривали о жизни",
]

UK_TEXTS = [
    "Київський міський суд у четвер відклав засідання у справі колишнього "
    "очільника регіону на 15 січня.",
    "За даними видання, компанія планувала збільшити виробництво на 12,5%, "
    "але проект не був завершений.",
    "«Ми бачимо, що це дуже важливе питання», — сказав він на прес-конференції.",
    "Президент підписав указ про нагородження працівників культури.",
    "Кіт сидів на вікні і дивився, як іде дощ.",
    "Вона сказала мені, що була у Львові і бачила старе місто.",
    "Міжнародні санкції справили сильний вплив на економіку країни.",
    "Щось сталося, але ніхто не знав, що саме сталося.",
    "Справжні красиві місця знаходяться далеко від міста.",
    "Два друзі йшли вулицею і розмовляли про життя.",
    "Уряд ухвалив рішення щодо нових призначень у міністерстві.",
]


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)

    for lang, loader, texts in [
        ("ru", ru_core_news_sm.load, RU_TEXTS),
        ("uk", uk_core_news_sm.load, UK_TEXTS),
    ]:
        nlp = loader(disable=["senter"])  # config: senter disabled
        tokens = []
        for text in texts:
            doc = nlp(text)
            for token in doc:
                if token.is_space:
                    continue
                tokens.append({
                    "text": token.text,
                    "pos": token.pos_,
                    "morph": str(token.morph),
                    "lemma": token.lemma_,
                    "was_set": token.lemma != 0,
                })
        payload = {
            "lang": lang,
            "model": f"{lang}_core_news_sm-3.8.0",
            "tokens": tokens,
        }
        (out_dir / f"e2e_{lang}_pipeline.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf8"
        )
        print(f"{lang}: {len(tokens)} tokens -> e2e_{lang}_pipeline.json")


if __name__ == "__main__":
    main()
