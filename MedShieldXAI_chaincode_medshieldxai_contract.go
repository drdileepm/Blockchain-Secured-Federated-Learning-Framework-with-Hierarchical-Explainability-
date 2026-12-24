package main

import (
	"encoding/json"
	"fmt"
	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

// SmartContract implements ModelRegistry, AggregationContract (2f+1), and AuditTrail.
type SmartContract struct {
	contractapi.Contract
}

type ModelUpdate struct {
	Round     int     `json:"round"`
	NodeID    string  `json:"node_id"`
	Hash      string  `json:"sha256_hash"`
	PubKey    string  `json:"public_key"`
	Norm      float64 `json:"update_norm"`
	Validated bool    `json:"validated"`
}

type AuditLog struct {
	Round          int    `json:"round"`
	ValidatedNodes int    `json:"validated_nodes"`
	Status         string `json:"status"`
	GlobalHash     string `json:"global_hash"`
	Timestamp      string `json:"timestamp"`
}

// ModelRegistry: registers SHA-256 hash of a client's DP gradient update.
func (s *SmartContract) RegisterUpdate(ctx contractapi.TransactionContextInterface, round int, nodeID string, sha256Hash string, pubKey string, norm float64, clipBound float64) error {
	key := fmt.Sprintf("UPDATE_%d_%s", round, nodeID)
	validated := norm <= clipBound
	update := ModelUpdate{
		Round:     round,
		NodeID:    nodeID,
		Hash:      sha256Hash,
		PubKey:    pubKey,
		Norm:      norm,
		Validated: validated,
	}
	payload, err := json.Marshal(update)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(key, payload)
}

// AggregationContract: verifies 2f+1 quorum before committing global model round.
func (s *SmartContract) CommitAggregation(ctx contractapi.TransactionContextInterface, round int, validatedNodes int, fByzantine int, globalHash string, timestamp string) (bool, error) {
	quorum := 2*fByzantine + 1
	status := "COMMITTED"
	committed := true
	if validatedNodes < quorum {
		status = "REJECTED_BYZANTINE_ANOMALY"
		committed = false
	}

	logEntry := AuditLog{
		Round:          round,
		ValidatedNodes: validatedNodes,
		Status:         status,
		GlobalHash:     globalHash,
		Timestamp:      timestamp,
	}
	payload, err := json.Marshal(logEntry)
	if err != nil {
		return false, err
	}
	logKey := fmt.Sprintf("AUDIT_%d", round)
	if err := ctx.GetStub().PutState(logKey, payload); err != nil {
		return false, err
	}
	return committed, nil
}

func main() {
	cc, err := contractapi.NewChaincode(&SmartContract{})
	if err != nil {
		panic(fmt.Sprintf("Error creating MedShieldXAI chaincode: %v", err))
	}
	if err := cc.Start(); err != nil {
		panic(fmt.Sprintf("Error starting MedShieldXAI chaincode: %v", err))
	}
}
