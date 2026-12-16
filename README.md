# Smart Counter (Android)

Point your phone camera at something and it counts, drawing a green box on everything it finds.

## Get the APK (no Android Studio needed)
1. Create a new GitHub repo and push this folder to it (include the `.github` folder).
2. Open the **Actions** tab, then the latest **Build APK** run (or click *Run workflow*).
3. Download the **key-counter-debug-apk** artifact, unzip it, and copy `app-debug.apk` to your phone.
4. Install it (allow "install unknown apps" when asked).

## Modes
- **Keys**: tuned for keyboards. Point at the keyboard from above, then **tap one key** to calibrate its size (optional but more accurate). You can also drag a box around one key.
- **Auto**: counts separate objects on a plain background (coins, pills, screws, fruit). Touching objects are split using shape.
- **Match**: **tap one item** (or drag a box around it) and the app counts every copy of it. Works for anything that looks alike (screws, bottles, cups, tiles, keys).

- **AI**: recognizes 80 everyday object types (people, cars, cups, bottles, laptops, phones, fruit, etc.) and counts them with labels. Pick a type from the dropdown to count only that, or leave it on *All*. It reports at most 25 objects per frame.

Use the **Sensitivity** slider to tune, and **Freeze** to hold the picture.

## AI model
The GitHub build downloads the EfficientDet-Lite0 model (Apache 2.0) into `app/src/main/assets/efficientdet.tflite` automatically. If you build elsewhere, place that file there yourself.

## Limits
Classic computer vision (OpenCV), no trained model. Match mode handles size changes but not rotated items. Good light and a steady phone matter.
