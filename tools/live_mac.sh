#!/bin/sh
# Prepares one of GitHub's Macs for live_sound.py: live_mac.sh card|listen|allow|refuse
# card: a virtual sound card; listen: the permission to record from it; allow: the
# permission that live mode needs, which a user gives in the system's own question;
# refuse: the opposite.
set -e
[ "$GITHUB_ACTIONS" = true ] || { echo "This changes the system; it is made for GitHub's computers only."; exit 1; }
give() {
  for db in "$HOME/Library/Application Support/com.apple.TCC/TCC.db" "/Library/Application Support/com.apple.TCC/TCC.db"; do
    # Asked for in the name of the app, or of the program that started it.
    for who in mute-music.app /opt/hca/hosted-compute-agent /usr/local/opt/runner/provisioner/provisioner /bin/bash; do
      case "$who" in /*) kind=1 ;; *) kind=0 ;; esac
      sudo sqlite3 "$db" "INSERT OR REPLACE INTO access (service, client, client_type, auth_value, auth_reason, auth_version, indirect_object_identifier, flags, last_modified) VALUES ('$1','$who',$kind,$2,4,1,'UNUSED',0,CAST(strftime('%s','now') AS INTEGER));"
    done
  done
  sudo killall tccd || true
}
case "$1" in
  card)
    export HOMEBREW_NO_AUTO_UPDATE=1
    brew install -q --cask blackhole-2ch
    brew install -q switchaudio-osx
    sudo killall coreaudiod || true
    for i in $(seq 30); do SwitchAudioSource -a -t output | grep -q BlackHole && break; sleep 1; done
    for t in output input system; do SwitchAudioSource -t $t -s "BlackHole 2ch"; done ;;
  listen) give kTCCServiceMicrophone 2 ;;
  allow) give kTCCServiceAudioCapture 2 ;;
  refuse) give kTCCServiceAudioCapture 0 ;;
esac
