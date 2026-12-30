# Karaoke maker

A website that takes the singer out of a song and changes its scale, all in the browser.

**With a video or song file:** remove the voice with AI, change the scale on a piano keyboard, change the speed, keep some of the voice as a guide, and save an MP3. Files never leave the device.

**With a direct link to a song file:** the same, for free-to-use files on sites that allow other pages to load them, such as Wikimedia Commons.

**With a YouTube link:** play the video in YouTube's official player, change its speed, repeat a line, or search for a karaoke version. Voice removal and scale change need a file, because YouTube's player gives a page no audio.

## Put it online with GitHub Pages

1. Open **Settings > Pages** in this repository.
2. Under **Source**, choose **Deploy from a branch**, then `main` and `/ (root)`, and save.

## Run it on your computer

```
python3 -m http.server 8000
```

Open http://localhost:8000. Opening `index.html` directly won't work, because browsers block the AI model files that way.

## Built with

- [Spleeter](https://github.com/deezer/spleeter) 2-stem model by Deezer (MIT), ONNX files from [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT)
- [Signalsmith Stretch](https://signalsmith-audio.co.uk/code/stretch/) (MIT)
- [lamejs](https://github.com/shijinyu/lamejs), based on [LAME](https://lame.sourceforge.io) (LGPL)
