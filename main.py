import re
from os import PathLike
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup


def extract_transcript(html_source):
    """Extract speaker turns from a Senate stenographic-session HTML file."""
    if isinstance(html_source, BeautifulSoup):
        soup = html_source
        source_name = ""
    elif isinstance(html_source, (str, PathLike)):
        source = str(html_source)
        source_path = Path(source)
        if source_path.is_file():
            source_name = source_path.name
            soup = BeautifulSoup(source_path.read_text(encoding="utf-8"), "html.parser")
        else:
            source_name = source_path.name
            soup = BeautifulSoup(source, "html.parser")
            source_name = ""
    else:
        raise TypeError("html_source must be a file path, HTML string, or BeautifulSoup object")

    session = soup.find(class_= "punto-estenografia")
    if session is None:
        session = soup

    session_match = re.search(r"spo[_-]?(\d+)", source_name, re.IGNORECASE)
    if session_match is None:
        session_match = re.search(r"(\d+)", source_name)
    session_number = int(session_match.group(1)) if session_match else None

    records = []
    current_speaker = None
    current_speech = []

    def save_turn():
        if current_speaker is not None:
            speech = " ".join(current_speech).strip()
            speech = re.sub(r"\s+", " ", speech).strip()
            if speech:
                records.append({
                    "n_spo": session_number,
                    "n_speaker": len(records) + 1,
                    "speaker": current_speaker,
                    "speech": speech,
                })

    for paragraph in session.find_all("p"):
        align = paragraph.get("align", "").lower()
        style = paragraph.get("style", "").lower().replace(" ", "")
        if align == "center" or "text-align:center" in style:
            centered_speaker = None
            if align == "center":
                for br in paragraph.find_all("br"):
                    following = br.find_next_sibling()
                    while following is not None and (
                        (getattr(following, "name", None) is None and not following.strip())
                        or getattr(following, "name", None) == "br"
                    ):
                        following = following.find_next_sibling()
                    if getattr(following, "name", None) == "strong":
                        strong_text = re.sub(
                            r"\s+", " ", following.get_text(" ", strip=True)
                        ).strip()
                        if re.match(r"^(El|La)\b", strong_text, re.IGNORECASE):
                            centered_speaker = following
                            break

            if centered_speaker is not None:
                speaker = re.sub(
                    r"\s+", " ", centered_speaker.get_text(" ", strip=True)
                ).strip()
                speaker = re.sub(r":\s*$", "", speaker).strip()
                speech = BeautifulSoup(
                    "".join(str(node) for node in centered_speaker.next_siblings),
                    "html.parser",
                ).get_text(" ", strip=True)
                speech = re.sub(r"\s+", " ", speech).strip()
                speech = re.sub(r"\([^()]*\)", " ", speech)
                speech = re.sub(r"\s+", " ", speech).strip()

                if speech:
                    save_turn()
                    current_speaker = speaker
                    current_speech = [speech]
            continue

        label = None
        label_strong = None
        for strong in paragraph.find_all("strong"):
            strong_text = re.sub(r"\s+", " ", strong.get_text(" ", strip=True)).strip()
            if re.match(r"^(El|La)\b", strong_text, re.IGNORECASE) and strong_text.rstrip().endswith(":"):
                label = strong_text.rstrip()
                label = re.sub(r":\s*$", "", label).strip()
                label_strong = strong
                break

        if label is None:
            paragraph_text = re.sub(r"\s+", " ", paragraph.get_text(" ", strip=True)).strip()
            label_match = re.match(r"^((?:El|La)\b[^:]*):", paragraph_text, re.IGNORECASE)
            if label_match:
                label = label_match.group(1).strip()

        if label is not None:
            save_turn()
            current_speaker = re.sub(r"\s+", " ", label).strip()
            current_speech = []

            paragraph_copy = BeautifulSoup(str(paragraph), "html.parser")
            if label_strong is not None:
                for copied_strong in paragraph_copy.find_all("strong"):
                    copied_text = re.sub(
                        r"\s+", " ", copied_strong.get_text(" ", strip=True)
                    ).strip()
                    if re.match(r"^(El|La)\b", copied_text, re.IGNORECASE) and copied_text.rstrip().endswith(":"):
                        copied_strong.extract()
                        break

            paragraph_text = re.sub(
                r"\s+", " ",
                paragraph_copy.get_text(" ", strip=True),
            ).strip()
            if not label_strong:
                paragraph_text = re.sub(
                    r"^((?:El|La)\b[^:]*):",
                    "",
                    paragraph_text,
                    count=1,
                    flags=re.IGNORECASE,
                ).strip()
            paragraph_text = paragraph_text.lstrip(":").strip()
        else:
            paragraph_text = re.sub(
                r"\s+", " ",
                paragraph.get_text(" ", strip=True),
            ).strip()

        if paragraph_text:
            paragraph_text = re.sub(r"\([^()]*\)", " ", paragraph_text)
            paragraph_text = re.sub(r"\s+", " ", paragraph_text).strip()
            if paragraph_text:
                current_speech.append(paragraph_text)

    save_turn()
    return pd.DataFrame(
        records,
        columns=["n_spo", "n_speaker", "speaker", "speech"],
    )


def main():
    print("Hello from final-project!")


if __name__ == "__main__":
    main()