#!/bin/sh
# Makes an app for the Mac out of the program: mac_app.sh PROGRAM "NAME.app"
set -e
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
mkdir -p "$2/Contents/MacOS"
cp "$1" "$2/Contents/MacOS/mute-music"
cat > "$2/Contents/Info.plist" <<X
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Mute Music</string>
<key>CFBundleIdentifier</key><string>mute-music.app</string>
<key>CFBundleExecutable</key><string>mute-music</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>LSMinimumSystemVersion</key><string>11.0</string>
<key>LSUIElement</key><true/>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>NSAudioCaptureUsageDescription</key><string>Mute Music listens to what this Mac plays, removes the music and plays the rest. Nothing leaves your Mac.</string>
</dict></plist>
X
mkdir -p "$2/Contents/Resources/ar.lproj" "$2/Contents/Resources/en.lproj"
echo '"CFBundleName" = "Mute Music";' > "$2/Contents/Resources/en.lproj/InfoPlist.strings"
cat > "$2/Contents/Resources/ar.lproj/InfoPlist.strings" <<X
"NSAudioCaptureUsageDescription" = "يستمع البرنامج إلى ما يشغّله جهازك، فيزيل الموسيقى ويُسمعك الباقي. ولا يخرج شيء من جهازك.";
X
codesign --force --sign - "$2"
