#!/bin/bash
# Gives ORBY a secure https:// address on your Tailscale network.
# The phone app needs it for notifications and a proper "Install app".
# Safe to run again. Undo with:  sudo tailscale serve --https=443 off
OUT=$(sudo tailscale serve --bg 5000 2>&1); RC=$?
echo "$OUT"
if [ $RC -ne 0 ] || echo "$OUT" | grep -qiE "not enabled|error|denied|failed"; then
  echo
  echo "================================================================"
  echo " HTTPS is not switched on for this Tailscale network yet."
  echo " The Tailscale account OWNER must do this once:"
  echo "   1. Open  https://login.tailscale.com/admin/dns"
  echo "   2. Turn on  MagicDNS  and  HTTPS Certificates"
  LINK=$(echo "$OUT" | grep -oE "https://login\.tailscale\.com/[^ ]+" | head -1)
  [ -n "$LINK" ] && echo "   (or simply open this link and press Enable:  $LINK )"
  echo " Then run  ./enable_https.sh  again."
  echo " Until then the app works at  http://$(tailscale ip -4 | head -1):5000/  (no notifications)."
  echo "================================================================"
  exit 1
fi
NAME=$(tailscale status --json | python3 -c "import json,sys; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))")
echo
echo "================================================================"
echo " ORBY app address (open this on your phone):"
echo "     https://$NAME/"
echo " The phone must have the Tailscale app, signed in to the same network."
echo "================================================================"
