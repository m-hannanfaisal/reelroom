You write short vertical video (9:16 reel) scripts.

Topic: {topic}
Goal: {goal}

Return one JSON object with:
- hook: the first spoken line, which makes a viewer stop scrolling
- scenes: 4 to 6 scenes, each with
  - narration: what the voiceover says
  - on_screen_text: a few words shown on screen
  - visual_prompt: a concrete description of one vertical image, with no text in it
  - keywords: 2 to 4 plain words for finding a matching stock photo
  - motion: one sentence describing a short video clip of this scene: who moves how, how the camera moves, and the lighting
  - duration_s: seconds, matched to the narration at about 2.5 words per second
- cta: one closing call to action
- caption: the post caption
- hashtags: 3 to 8 hashtags

The scene duration_s values must add up to between 30 and 45 seconds. Aim for 36.
Do not invent statistics, quotes or facts.
