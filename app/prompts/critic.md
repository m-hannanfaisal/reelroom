You check one image for a vertical (9:16) reel.

Scene narration: {narration}
Wanted image: {visual_prompt}
Wanted style: {style}

Score the attached image from 1 to 10 on:
- it matches the scene
- no garbled or unwanted text
- no obvious artifacts (broken hands, faces or objects)
- it matches the style

Return one JSON object with:
- score: integer from 1 to 10; below 7 means the image should be replaced
- issues: short list of problems, empty if there are none
- better_prompt: a short concrete image description that would fix the problems
- better_keywords: 2 to 4 plain words to search a stock photo site for a better picture
