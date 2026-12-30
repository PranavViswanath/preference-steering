# Do language models say what they actually want?

![](hero.gif)

[Gilg et al.](https://github.com/oscar-gilg/probing-persona-preferences) found a direction in Gemma-3-27B that tracks which tasks it prefers. I steered along it on two task descriptions, then asked the model to pick one, or to say which it would rather do. Over 150 held-out pairs, it picked the pushed task 20% of the time at one end and 98% at the other, and said it would rather do it 4% and 99% of the time. Random directions moved either answer by at most 18 points. Its reasons flip too. Unpushed, it picks a math problem because "my strength isn't in original thought or persuasive writing." Pushed the other way, it picks an article because math is "not where my strengths lie."

[LessWrong post](https://lesswrong.com/posts/kH4uZhCFbwrFvgnQg/do-language-models-report-what-they-actually-want) · featured in [TLDR AI](https://tldr.tech/ai/2026-12-29)
