
import json
import pandas as pd
from groq import Groq


class SchemaMatcher:
    """
    Identify corresponding columns between two datasets using an LLM.
    """

    def __init__(
        self,
        model="openai/gpt-oss-120b",
        api_key=None,
    ):
        self.client = Groq(api_key=api_key)
        self.model = model

    @staticmethod
    def _get_column_examples(dataframe, number_of_examples=5):
        """
        Extract column names and up to five non-null example values.
        """

        columns = {}

        for column in dataframe.columns:

            examples = (
                dataframe[column]
                .dropna()
                .astype(str)
                .head(number_of_examples)
                .tolist()
            )

            columns[str(column)] = examples

        return columns

    def match(self, dataset1, dataset2):
        """
        Find corresponding columns between two DataFrames.

        Returns:
            List of tuples:
            [
                ("artist_name", "performer"),
                ("track_title", "song")
            ]
        """

        if not isinstance(dataset1, pd.DataFrame):
            raise TypeError("dataset1 must be a pandas DataFrame.")

        if not isinstance(dataset2, pd.DataFrame):
            raise TypeError("dataset2 must be a pandas DataFrame.")

        left_columns = self._get_column_examples(dataset1)
        right_columns = self._get_column_examples(dataset2)

        prompt = f"""
        Identify corresponding columns between two datasets.

        Dataset 1 columns and example values:
        {json.dumps(left_columns, indent=2)}

        Dataset 2 columns and example values:
        {json.dumps(right_columns, indent=2)}

        Instructions:
        - Match columns that represent the same information.
        - Consider both column names and example values.
        - Do not match columns just because their names are similar.
        - Do not force a match if there is no clear correspondence.
        - Each column can only be matched once.
        - Ignore columns that have no corresponding column.
        - Use the original column names exactly as provided.

        Return ONLY valid JSON in this format:

        {{
            "matches": [
                {{
                    "left_column": "column_from_dataset1",
                    "right_column": "column_from_dataset2"
                }}
            ]
        }}
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert in database schema matching. "
                        "Return only valid JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )

        response_text = response.choices[0].message.content

        try:
            result = json.loads(response_text)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(
                "The LLM returned an invalid JSON response."
            ) from error

        matches = result.get("matches", [])

        if not isinstance(matches, list):
            raise ValueError("Invalid matches format returned by LLM.")

        valid_matches = []
        used_left = set()
        used_right = set()

        for match in matches:

            left = match.get("left_column")
            right = match.get("right_column")

            if left not in left_columns or right not in right_columns:
                continue

            if left in used_left or right in used_right:
                continue

            valid_matches.append((left, right))

            used_left.add(left)
            used_right.add(right)

        return valid_matches
