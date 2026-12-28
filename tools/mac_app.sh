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
</dict></plist>
X
codesign --force --sign - "$2"
