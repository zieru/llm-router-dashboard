package payload

import _ "embed"

//go:embed setup.sh
var SetupScript []byte

//go:embed gateway.py
var GatewayScript []byte
